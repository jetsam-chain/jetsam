use super::*;
use std::io::Write as _;

const TOKEN: &str = "0123456789abcdef0123456789abcdef-test-token";

fn request(body: &str, token: Option<&str>) -> Vec<u8> {
    let auth = token.map(|t| format!("Authorization: Bearer {t}\r\n")).unwrap_or_default();
    format!("POST /cosign HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{auth}\r\n{body}", body.len()).into_bytes()
}

/// A connected pair on loopback: (the client's end, the server's end).
fn pair() -> (TcpStream, TcpStream) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
    let (s, _) = l.accept().unwrap();
    (c, s)
}

/// F3: a client that sends one byte every 200 ms is cut at the request's deadline (1 s here), not held for hours
/// by a timeout that each byte renews.
#[test]
fn a_trickling_client_is_cut_at_the_request_deadline() {
    let (mut c, mut s) = pair();
    let bytes = request("{}", Some(TOKEN));
    let writer = std::thread::spawn(move || {
        for b in bytes {
            if c.write_all(&[b]).is_err() {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    });
    let t = Instant::now();
    let r = read_request_within(&mut s, Instant::now() + Duration::from_secs(1), Some(TOKEN));
    assert!(r.is_err(), "a request not complete at its deadline is refused");
    assert!(t.elapsed() < Duration::from_millis(1_800), "cut at the deadline, not later: {:?}", t.elapsed());
    drop(s);
    let _ = writer.join();
}

/// F3: without the collector's token (absent or wrong) nothing is answered, and the body is not even read.
#[test]
fn a_request_without_the_collectors_token_is_refused() {
    for token in [None, Some("wrong-token-wrong-token-wrong-token-xx")] {
        let (mut c, mut s) = pair();
        c.write_all(&request("{\"x\":1}", token)).unwrap();
        let r = read_request_within(&mut s, Instant::now() + Duration::from_secs(2), Some(TOKEN));
        assert!(format!("{:#}", r.unwrap_err()).contains("UNAUTHENTICATED"), "{token:?}");
    }
    let (mut c, mut s) = pair();
    c.write_all(&request("{\"x\":1}", Some(TOKEN))).unwrap();
    assert_eq!(read_request_within(&mut s, Instant::now() + Duration::from_secs(2), Some(TOKEN)).unwrap(), b"{\"x\":1}");
}

/// F3: slow connections held open (64, the single-threaded listener of before was held by one) do not keep the
/// collector out: its request reaches the inbox at once, the slow ones never do.
#[test]
fn slow_strangers_do_not_keep_the_collector_out() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let svc = spawn(l, Some(zeroize::Zeroizing::new(TOKEN.to_string())), Duration::from_secs(3)).unwrap();
    let mut strangers = Vec::new();
    for _ in 0..64 {
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(b"POST /cos").unwrap();
        strangers.push(c);
    }
    std::thread::sleep(Duration::from_millis(200));
    let t = Instant::now();
    let mut c = TcpStream::connect(addr).unwrap();
    c.write_all(&request("{\"ok\":true}", Some(TOKEN))).unwrap();
    let (_, body) = svc.inbox.recv_timeout(Duration::from_secs(2)).expect("the collector's request is delivered");
    assert_eq!(body, b"{\"ok\":true}");
    assert!(t.elapsed() < Duration::from_secs(2));
    assert!(svc.inbox.recv_timeout(Duration::from_secs(4)).is_err(), "no stranger's request is ever delivered");
    assert!(svc.refused.load(std::sync::atomic::Ordering::SeqCst) >= 1, "the strangers are counted as refused");
}

/// F3: the token file is read like a key: the owner's only, no symbolic link, at least 32 characters.
#[test]
fn the_token_file_is_the_owners_only_and_long_enough() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("token");
    std::fs::write(&p, format!("{TOKEN}\n")).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(load_token(&p).is_err(), "0644 refused");
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(load_token(&p).unwrap().as_str(), TOKEN);
    std::fs::write(&p, "short").unwrap();
    assert!(load_token(&p).is_err(), "too short refused");
    let link = dir.path().join("link");
    std::fs::write(&p, TOKEN).unwrap();
    std::os::unix::fs::symlink(&p, &link).unwrap();
    assert!(load_token(&link).is_err(), "a symbolic link refused");
}

/// F3: beyond MAX_READERS connections being read, a new one is closed at once (not queued behind them).
#[test]
fn beyond_the_readers_a_connection_is_closed_at_once() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let svc = spawn(l, Some(zeroize::Zeroizing::new(TOKEN.to_string())), Duration::from_secs(5)).unwrap();
    let held: Vec<TcpStream> = (0..MAX_READERS).map(|_| TcpStream::connect(addr).unwrap()).collect();
    std::thread::sleep(Duration::from_millis(300));
    let mut extra = TcpStream::connect(addr).unwrap();
    extra.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let t = Instant::now();
    let mut b = [0u8; 1];
    let n = extra.read(&mut b);
    assert!(matches!(n, Ok(0)) || n.is_err() && t.elapsed() < Duration::from_millis(1_900), "closed at once: {n:?} after {:?}", t.elapsed());
    assert!(t.elapsed() < Duration::from_millis(1_900), "{:?}", t.elapsed());
    assert!(svc.refused.load(std::sync::atomic::Ordering::SeqCst) >= 1);
    drop(held);
}
