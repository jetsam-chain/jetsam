//! v1.7.4 (security review F3): the co-signer's listener, out of the relayer's main loop.
//!
//! Before: `POST /cosign` answered to whoever reached the port, one connection at a time inside the main loop, a
//! 5 s timeout renewed by every byte read (a client sending a byte every 4 s held the co-signer for hours), and a
//! global budget of 30 requests a minute spent by any connection. Now:
//! * the collector authenticates: `Authorization: Bearer <token>` (the token file shared by the collector and its
//!   co-signer, 0600, at least 32 characters), checked before the body is read; a request without it is closed;
//! * the whole request must arrive within [`REQUEST_DEADLINE`] (one deadline, not one timeout a read);
//! * the requests are read on their own threads (at most [`MAX_READERS`] at once, the rest closed at once), off the
//!   main loop, which only answers the authenticated requests handed to it ([`Listener::inbox`]).

use std::io::Read as _;
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The whole request (head and body) must arrive within this.
pub const REQUEST_DEADLINE: Duration = Duration::from_secs(5);
/// At most this many requests read at once (each on a thread of [`READER_STACK`] bytes); a connection beyond them
/// is closed at once (and counted refused). With [`REQUEST_DEADLINE`], keeping the collector out takes this many
/// connections held open together, renewed every 5 s (the full answer is Tor v3 client authorization on the onion).
pub const MAX_READERS: usize = 256;
/// A reader thread's stack.
pub const READER_STACK: usize = 64 * 1024;
/// Authenticated requests waiting for the main loop; beyond, closed (and counted refused).
pub const INBOX: usize = 64;
/// A token shorter than this is refused (a random token of 32 characters or more).
pub const MIN_TOKEN_LEN: usize = 32;

/// The collector's token (`[cosign] auth_token_file`, `[[quorum.cosigners]] token_file`): opened without following a
/// symbolic link, the owner's only (0600 or 0400), at least [`MIN_TOKEN_LEN`] printable characters, no space.
pub fn load_token(path: &Path) -> anyhow::Result<zeroize::Zeroizing<String>> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let mut f = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .map_err(|e| anyhow::anyhow!("token {}: {e} (a symbolic link is refused: name the file itself)", path.display()))?;
    let meta = f.metadata()?;
    anyhow::ensure!(meta.is_file(), "token {}: not a regular file", path.display());
    anyhow::ensure!(meta.mode() & 0o077 == 0, "token {}: mode {:o}, it must be readable by its owner only (0600 or 0400)", path.display(), meta.mode() & 0o777);
    // SAFETY: geteuid has no precondition.
    let euid = unsafe { libc::geteuid() };
    anyhow::ensure!(meta.uid() == euid, "token {}: owned by uid {}, not by this process's uid {euid}", path.display(), meta.uid());
    let mut text = zeroize::Zeroizing::new(String::new());
    f.read_to_string(&mut text)?;
    let t = text.trim();
    anyhow::ensure!(
        t.len() >= MIN_TOKEN_LEN && t.bytes().all(|b| b.is_ascii_graphic()),
        "token {}: at least {MIN_TOKEN_LEN} printable characters, no space",
        path.display()
    );
    Ok(zeroize::Zeroizing::new(t.to_string()))
}

/// Equal without telling, by its time, where two strings differ.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// The body of one `POST /cosign` (HTTP/1.x, `Content-Length`), all of it before `deadline`: headers at most 8 KiB,
/// the body at most [`crate::cosign::MAX_REQUEST_BYTES`]. With `token`, the request must carry
/// `Authorization: Bearer <token>`, checked before the body is read (`UNAUTHENTICATED` otherwise).
pub fn read_request_within(conn: &mut TcpStream, deadline: Instant, token: Option<&str>) -> anyhow::Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(1024);
    let mut buf = [0u8; 4096];
    let mut fill = |raw: &mut Vec<u8>, conn: &mut TcpStream| -> anyhow::Result<()> {
        let left = deadline.saturating_duration_since(Instant::now());
        anyhow::ensure!(!left.is_zero(), "the request did not arrive within its deadline");
        conn.set_read_timeout(Some(left))?;
        let n = conn.read(&mut buf).map_err(|e| anyhow::anyhow!("the request did not arrive within its deadline ({e})"))?;
        anyhow::ensure!(n > 0, "connection closed in the request");
        raw.extend_from_slice(&buf[..n]);
        Ok(())
    };
    let head_end = loop {
        if let Some(i) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        anyhow::ensure!(raw.len() < 8 * 1024, "headers too long");
        fill(&mut raw, conn)?;
    };
    anyhow::ensure!(head_end <= 8 * 1024, "headers too long");
    let text = std::str::from_utf8(&raw[..head_end])?;
    let mut lines = text.split("\r\n");
    anyhow::ensure!(lines.next().unwrap_or_default().starts_with("POST /cosign HTTP/1."), "only POST /cosign");
    let (mut len, mut auth) = (None, None);
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                len = Some(v.trim().parse::<usize>()?);
            } else if k.trim().eq_ignore_ascii_case("authorization") {
                auth = Some(v.trim().to_string());
            }
        }
    }
    if let Some(t) = token {
        let want = format!("Bearer {t}");
        anyhow::ensure!(auth.as_deref().is_some_and(|a| same(a.as_bytes(), want.as_bytes())), "UNAUTHENTICATED: no collector's token");
    }
    let len = len.ok_or_else(|| anyhow::anyhow!("no Content-Length"))?;
    anyhow::ensure!(len <= crate::cosign::MAX_REQUEST_BYTES, "body too long");
    while raw.len() < head_end + len {
        fill(&mut raw, conn)?;
    }
    anyhow::ensure!(raw.len() == head_end + len, "more bytes than its Content-Length");
    Ok(raw[head_end..].to_vec())
}

/// The listener's side for the main loop: the authenticated requests (their connection, to answer on, and their
/// body), and the count of connections closed unanswered (unauthenticated, late, malformed, or beyond the limits).
pub struct Listener {
    pub inbox: Receiver<(TcpStream, Vec<u8>)>,
    pub refused: Arc<AtomicU64>,
}

/// Starts the listener's thread on `listener` (blocking accept): each connection read on its own thread within
/// `deadline`, with `token` checked ([`read_request_within`]).
pub fn spawn(listener: TcpListener, token: Option<zeroize::Zeroizing<String>>, deadline: Duration) -> anyhow::Result<Listener> {
    listener.set_nonblocking(false)?;
    let (tx, rx) = std::sync::mpsc::sync_channel(INBOX);
    let refused = Arc::new(AtomicU64::new(0));
    let readers = Arc::new(AtomicUsize::new(0));
    let token: Arc<Option<zeroize::Zeroizing<String>>> = Arc::new(token);
    let refused2 = refused.clone();
    std::thread::Builder::new().name("cosign-listener".into()).spawn(move || {
        for conn in listener.incoming() {
            let Ok(mut conn) = conn else { continue };
            if readers.fetch_add(1, Ordering::SeqCst) >= MAX_READERS {
                readers.fetch_sub(1, Ordering::SeqCst);
                refused2.fetch_add(1, Ordering::SeqCst);
                continue; // dropped: closed at once
            }
            let (tx, token, readers, refused) = (tx.clone(), token.clone(), readers.clone(), refused2.clone());
            let spawned = std::thread::Builder::new().name("cosign-reader".into()).stack_size(READER_STACK).spawn(move || {
                let read = read_request_within(&mut conn, Instant::now() + deadline, token.as_ref().as_ref().map(|t| t.as_str()));
                readers.fetch_sub(1, Ordering::SeqCst);
                match read {
                    Ok(body) => {
                        let _ = conn.set_write_timeout(Some(Duration::from_secs(5)));
                        if tx.try_send((conn, body)).is_err() {
                            refused.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                    Err(_) => {
                        refused.fetch_add(1, Ordering::SeqCst);
                    }
                }
            });
            if spawned.is_err() {
                refused2.fetch_add(1, Ordering::SeqCst);
            }
        }
    })?;
    Ok(Listener { inbox: rx, refused })
}

#[cfg(test)]
#[path = "cosign_net_tests.rs"]
mod tests;
