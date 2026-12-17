use super::*;

fn genesis_body() -> GenesisBody {
    GenesisBody {
        index: 1,
        generation: 1,
        group_key: "00".repeat(48),
        commitments_digest: "00".repeat(32),
        network: "11".repeat(32),
        l1_chain_id: 31_337,
        l1_bridge: "22".repeat(20),
        h0_height: 0,
        h0_id: "33".repeat(32),
        h0_work: format!("01{}", "00".repeat(31)),
        created_unix: 1,
    }
}

#[test]
fn journal_replays_its_chain_and_its_signatures() {
    let dir = tempfile::tempdir().unwrap();
    {
        let mut j = Journal::open(dir.path()).unwrap();
        assert!(j.genesis.is_none());
        j.init_genesis(&genesis_body(), [0u8; 32]).unwrap();
        let ext = ExtendBody {
            from: 1,
            entries: vec![("44".repeat(32), "55".repeat(32), format!("02{}", "00".repeat(31)))],
        };
        j.append(RecordType::Extend, serde_json::to_vec(&ext).unwrap()).unwrap();
        let signed = SignedBody {
            statement_hash: "66".repeat(32),
            partial: "77".repeat(96),
            at_unix: 5,
        };
        j.append(RecordType::Signed, serde_json::to_vec(&signed).unwrap()).unwrap();
        assert_eq!(j.t_max(), Some(1));
    }
    let j = crate::testkit::reopen_journal(dir.path()).unwrap();
    assert_eq!(j.genesis, Some(genesis_body()));
    assert_eq!(j.t_max(), Some(1));
    assert_eq!(j.entry(1).unwrap().id, [0x44u8; 32]);
    assert_eq!(j.entry(0).unwrap().id, [0x33u8; 32]);
    assert_eq!(j.signed.get(&[0x66u8; 32]), Some(&[0x77u8; 96]));
    assert_eq!(j.head().0, 3);
    assert!(j.halted.is_none());
}

#[test]
fn signer_truncated_tail_is_discarded_only_before_release() {
    let dir = tempfile::tempdir().unwrap();
    let path = {
        let mut j = Journal::open(dir.path()).unwrap();
        j.init_genesis(&genesis_body(), [0u8; 32]).unwrap();
        j.path().to_path_buf()
    };
    let good = std::fs::metadata(&path).unwrap().len();
    // an interrupted write: a record cut in the middle
    let (record, _) = encode_record(&[9u8; 32], RecordType::Intent, b"{\"x\":1}");
    let mut f = OpenOptions::new().append(true).open(&path).unwrap();
    f.write_all(&record[..record.len() / 2]).unwrap();
    drop(f);
    let j = crate::testkit::reopen_journal(dir.path()).unwrap();
    assert!(j.halted.is_none(), "a cut tail is not a broken journal");
    assert_eq!(j.discarded_tail as u64, (record.len() / 2) as u64);
    assert_eq!(std::fs::metadata(&path).unwrap().len(), good, "the tail is cut off the file");
    assert_eq!(j.head().0, 1);
}

#[test]
fn signer_halts_on_broken_hash_chain() {
    let dir = tempfile::tempdir().unwrap();
    let path = {
        let mut j = Journal::open(dir.path()).unwrap();
        j.init_genesis(&genesis_body(), [0u8; 32]).unwrap();
        j.append(RecordType::Published, b"{}".to_vec()).unwrap();
        j.append(RecordType::Published, b"{}".to_vec()).unwrap();
        j.path().to_path_buf()
    };
    let mut bytes = std::fs::read(&path).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 0x01;
    std::fs::write(&path, &bytes).unwrap();
    let j = crate::testkit::reopen_journal(dir.path()).unwrap();
    assert!(j.halted.as_deref().is_some_and(|c| c.starts_with("BROKEN_JOURNAL")), "{:?}", j.halted);
}

#[test]
fn halt_persists_across_restarts() {
    let dir = tempfile::tempdir().unwrap();
    {
        let mut j = Journal::open(dir.path()).unwrap();
        j.init_genesis(&genesis_body(), [0u8; 32]).unwrap();
        j.halt("HALT_DEEP_DIVERGENCE", "test", 7).unwrap();
    }
    let j = crate::testkit::reopen_journal(dir.path()).unwrap();
    assert_eq!(j.halted.as_deref(), Some("HALT_DEEP_DIVERGENCE"));
}

#[test]
fn a_failed_write_is_an_error_and_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let mut j = Journal::open(dir.path()).unwrap();
    j.init_genesis(&genesis_body(), [0u8; 32]).unwrap();
    let before = j.head();
    j.fail_next_write = true;
    assert!(j.append(RecordType::Published, b"{}".to_vec()).is_err());
    assert_eq!(j.head(), before);
    drop(j);
    assert_eq!(crate::testkit::reopen_journal(dir.path()).unwrap().head(), before);
}

#[test]
fn signer_detects_journal_behind_published_head() {
    let dir = tempfile::tempdir().unwrap();
    let mut j = Journal::open(dir.path()).unwrap();
    j.init_genesis(&genesis_body(), [0u8; 32]).unwrap();
    j.append(RecordType::Published, b"{}".to_vec()).unwrap();
    j.append(RecordType::Published, b"{}".to_vec()).unwrap();
    let (n, head) = j.head();
    assert_eq!(n, 3);
    assert_eq!(j.check_published_head(3, &head), None);
    let h1 = j.record_hash(1).unwrap();
    assert_eq!(j.check_published_head(1, &h1), None, "an older published head on this chain");
    assert_eq!(j.check_published_head(4, &[7u8; 32]).as_deref(), Some("JOURNAL_BEHIND_PUBLISHED_HEAD"));
    assert_eq!(j.check_published_head(2, &[7u8; 32]).as_deref(), Some("JOURNAL_DIVERGES_FROM_PUBLISHED_HEAD"));
    drop(j);
    // the hashes are rebuilt by the replay
    let r = Journal::replay_readonly(dir.path()).unwrap();
    assert_eq!(r.record_hash(1), Some(h1));
    assert_eq!(r.check_published_head(3, &head), None);
}

/// The journal's `flock` belongs to the open file description, which a forked child shares until its
/// `exec` (`tests/fork_and_journal.rs` shows it): a unit test that forks makes the journal tests of the
/// same process fail at random ("locked by another signer instance"). So no unit test of the library
/// spawns a process (its test code: the `*_tests.rs` files and whatever follows `#[cfg(test)]`); a test
/// that must fork lives in a test binary of its own (`tests/`). Production code may spawn (the relayer's
/// prover command), and is tested from `tests/` when it does.
#[test]
fn no_unit_test_of_the_library_spawns_a_process() {
    let needle = concat!("process::", "Command");
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut found = Vec::new();
    for entry in std::fs::read_dir(&src).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if path.extension().is_none_or(|e| e != "rs") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let tests = if name.ends_with("_tests.rs") { text.as_str() } else { text.split_once("#[cfg(test)]").map_or("", |(_, t)| t) };
        if tests.contains(needle) {
            found.push(name);
        }
    }
    assert!(found.is_empty(), "unit tests that spawn a process (move them to tests/): {found:?}");
}

/// The bounded retry of the tests' reopenings ([`crate::testkit::reopen_journal`]) keeps the property it must not
/// hide: a journal still held is refused (after the 2 s), and an error that is no lock refusal comes at once.
#[test]
fn a_journal_still_held_is_refused_even_with_the_tests_retry() {
    let dir = tempfile::tempdir().unwrap();
    let held = Journal::open(dir.path()).unwrap();
    let t = std::time::Instant::now();
    let e = crate::testkit::reopen_journal(dir.path()).err().expect("a held journal is refused");
    assert!(e.to_string().contains("is locked by another signer instance"), "{e}");
    assert!(t.elapsed() >= std::time::Duration::from_secs(2), "retried for its 2 s");
    drop(held);
    assert!(crate::testkit::reopen_journal(dir.path()).is_ok());
    let file = dir.path().join("a-file");
    std::fs::write(&file, b"x").unwrap();
    let t = std::time::Instant::now();
    assert!(crate::testkit::reopen_journal(&file).is_err());
    assert!(t.elapsed() < std::time::Duration::from_secs(1), "another error is not retried");
}
