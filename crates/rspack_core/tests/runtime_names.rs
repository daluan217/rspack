//! Runtime specs resolve their names through the compilation's runtime names.

use std::{cmp::Ordering, sync::Arc};

use rspack_core::{RuntimeNameId, RuntimeNames, RuntimeSpec, cache::CacheCodec, compare_runtime};
use rspack_hash::{HashFunction, RspackHash, RspackHasher};

#[test]
fn runtime_names_are_ordered_by_name() {
  let runtime_names = Arc::new(RuntimeNames::new());
  // Intern the names out of alphabetical order: iteration must not depend on
  // the order the names were interned in.
  let spec = RuntimeSpec::from_names(&runtime_names, ["runtime_c", "runtime_a", "runtime_b"]);

  let names: Vec<String> = spec.iter().map(|name| name.to_string()).collect();
  assert_eq!(names, ["runtime_a", "runtime_b", "runtime_c"]);

  // `sorted_ids` follows the same order as `iter`.
  let sorted_ids: Vec<RuntimeNameId> = spec.sorted_ids().collect();
  assert_eq!(
    sorted_ids,
    names
      .iter()
      .map(|name| runtime_names.get(name).expect("interned"))
      .collect::<Vec<_>>()
  );
}

#[test]
fn frozen_snapshot_serves_reads_and_late_interns() {
  let runtime_names = Arc::new(RuntimeNames::new());
  let spec = RuntimeSpec::from_names(&runtime_names, ["b", "a"]);
  assert_eq!(spec.as_str(), "a_b");

  runtime_names.freeze();
  assert_eq!(spec.as_str(), "a_b");
  assert!(spec.contains("a"));
  assert!(!spec.contains("c"));
  assert_eq!(runtime_names.name(runtime_names.intern("a")).as_str(), "a");

  // A name interned after the freeze is added to the snapshot.
  let other = RuntimeSpec::from_names(&runtime_names, ["c"]);
  assert_eq!(other.as_str(), "c");
  assert_eq!(runtime_names.get("c"), Some(runtime_names.intern("c")));

  // A new collection phase keeps the ids stable.
  runtime_names.begin_collection();
  assert_eq!(runtime_names.name(runtime_names.intern("a")).as_str(), "a");
  assert_eq!(spec.as_str(), "a_b");
  assert_eq!(other.as_str(), "c");
}

#[test]
fn cacheable_roundtrip_interns_into_the_context_names() {
  let runtime_names = Arc::new(RuntimeNames::new());
  let spec = RuntimeSpec::from_names(&runtime_names, ["b", "a"]);

  let codec = CacheCodec::new(None);
  let bytes = codec.encode(&spec).expect("encode");
  let restored: RuntimeSpec = codec.decode(&bytes, Some(&runtime_names)).expect("decode");
  assert_eq!(restored, spec);
  assert_eq!(restored.as_str(), "a_b");
  assert!(
    restored
      .runtime_names()
      .is_some_and(|other| Arc::ptr_eq(other, &runtime_names))
  );

  // Without runtime names the cached names cannot be interned.
  assert!(codec.decode::<RuntimeSpec>(&bytes, None).is_err());
}

#[test]
fn identity_key_separates_names_with_underscores() {
  let runtime_names = Arc::new(RuntimeNames::new());
  let pair = RuntimeSpec::from_names(&runtime_names, ["a", "b"]);
  let single = RuntimeSpec::from_name(&runtime_names, "a_b");

  // The joined display key cannot tell the two sets apart.
  assert_eq!(pair.as_str(), "a_b");
  assert_eq!(single.as_str(), "a_b");

  assert_eq!(pair.identity_key(), "a_b");
  assert_eq!(single.identity_key(), "a\\_b");
  assert_ne!(pair, single);
  assert_ne!(compare_runtime(&pair, &single), Ordering::Equal);

  let hash = |spec: &RuntimeSpec| {
    let mut hasher = RspackHasher::new(&HashFunction::Xxhash64);
    RspackHash::hash(spec, &mut hasher);
    hasher.finish()
  };
  assert_ne!(hash(&pair), hash(&single));
}
