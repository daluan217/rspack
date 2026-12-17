use std::{
  cmp::Ordering,
  collections::hash_map,
  hash::Hash,
  sync::{LazyLock, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard},
};

use once_cell::sync::OnceCell;
use rspack_cacheable::{
  Error as CacheableError, cacheable,
  rkyv::{
    Place,
    rancor::{Fallible, Source},
    ser::{Allocator, Writer},
    string::ArchivedString,
    vec::{ArchivedVec, VecResolver},
    with::{ArchiveWith, DeserializeWith, SerializeWith},
  },
};
use rspack_hash::{RspackHash, RspackHasher};
use rspack_util::fx_hash::FxIndexSet;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use smol_str::{SmolStr, SmolStrBuilder};

use crate::{EntryOptions, EntryRuntime};

/// A dense, process-wide id for a runtime name.
///
/// Ids are handed out by [`RuntimeNamePool`] and never change for the lifetime
/// of the process, so a [`RuntimeBitmap`] keeps its meaning across compilations,
/// incremental rebuilds and in-memory cache entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RuntimeNameId(u32);

impl RuntimeNameId {
  #[inline]
  fn index(self) -> usize {
    self.0 as usize
  }
}

#[derive(Default)]
struct RuntimeNamePoolInner {
  /// `id -> name`: the position inside the index set *is* the id.
  names: FxIndexSet<SmolStr>,
  /// Ids sorted by name, so iteration/ordering semantics do not depend on the
  /// order names were first interned (worker runtime names are interned while
  /// modules are parsed in parallel).
  order: Vec<RuntimeNameId>,
  /// `id -> position inside order`.
  rank: Vec<u32>,
}

impl RuntimeNamePoolInner {
  fn intern(&mut self, name: &str) -> RuntimeNameId {
    if let Some(index) = self.names.get_index_of(name) {
      return RuntimeNameId(index as u32);
    }

    let name = SmolStr::new(name);
    let (index, _) = self.names.insert_full(name.clone());
    let id = RuntimeNameId(index as u32);

    // Keep `order` sorted by name and refresh shifted ranks. The pool holds one
    // entry per distinct runtime name, so the shift is negligible.
    let position = self.order.partition_point(|other| {
      self
        .names
        .get_index(other.index())
        .is_some_and(|other| other <= &name)
    });
    self.order.insert(position, id);
    self.rank.push(0);
    for (rank, id) in self.order.iter().enumerate() {
      self.rank[id.index()] = rank as u32;
    }

    id
  }

  fn name(&self, id: RuntimeNameId) -> SmolStr {
    self
      .names
      .get_index(id.index())
      .cloned()
      .unwrap_or_default()
  }

  fn sort_ids(&self, ids: &mut SmallVec<[RuntimeNameId; 4]>) {
    if ids.len() > 1 {
      ids.sort_unstable_by_key(|id| self.rank[id.index()]);
    }
  }
}

static RUNTIME_NAME_POOL: LazyLock<RwLock<RuntimeNamePoolInner>> = LazyLock::new(Default::default);

fn read_pool() -> RwLockReadGuard<'static, RuntimeNamePoolInner> {
  RUNTIME_NAME_POOL
    .read()
    .unwrap_or_else(PoisonError::into_inner)
}

fn write_pool() -> RwLockWriteGuard<'static, RuntimeNamePoolInner> {
  RUNTIME_NAME_POOL
    .write()
    .unwrap_or_else(PoisonError::into_inner)
}

/// Process-wide interner for runtime names.
///
/// Runtime names come from the user's `entry` / `entry.runtime` configuration,
/// from `runtimeChunk`, and from a few internally synthesized names (worker
/// entries, the module executor). They are interned while the module graph is
/// built and never removed, which is what makes [`RuntimeNameId`] stable enough
/// to be stored inside cached and incrementally recovered [`RuntimeSpec`]s.
pub struct RuntimeNamePool;

impl RuntimeNamePool {
  /// Intern `name`, returning its stable id.
  pub fn intern(name: &str) -> RuntimeNameId {
    if let Some(id) = Self::get(name) {
      return id;
    }
    write_pool().intern(name)
  }

  /// Look up the id of an already interned name.
  pub fn get(name: &str) -> Option<RuntimeNameId> {
    read_pool()
      .names
      .get_index_of(name)
      .map(|index| RuntimeNameId(index as u32))
  }

  /// The name of `id`.
  pub fn name(id: RuntimeNameId) -> SmolStr {
    read_pool().name(id)
  }

  /// How many runtime names have been interned so far.
  pub fn len() -> usize {
    read_pool().names.len()
  }

  /// All interned runtime names, ordered by name.
  pub fn names() -> Vec<SmolStr> {
    let inner = read_pool();
    inner.order.iter().map(|id| inner.name(*id)).collect()
  }
}

/// A canonical bitmap over [`RuntimeNameId`]s.
///
/// Canonical means trailing zero words are trimmed, so equal sets always have
/// equal representations and therefore equal hashes.
#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(allocative, derive(rspack_allocative::Allocative))]
pub struct RuntimeBitmap {
  words: SmallVec<[u64; 1]>,
}

impl RuntimeBitmap {
  pub fn insert(&mut self, id: RuntimeNameId) {
    let index = id.index();
    let word = index / 64;
    if self.words.len() <= word {
      self.words.resize(word + 1, 0);
    }
    self.words[word] |= 1u64 << (index % 64);
  }

  pub fn contains(&self, id: RuntimeNameId) -> bool {
    let index = id.index();
    self
      .words
      .get(index / 64)
      .is_some_and(|word| (word >> (index % 64)) & 1 == 1)
  }

  pub fn len(&self) -> usize {
    self
      .words
      .iter()
      .map(|word| word.count_ones() as usize)
      .sum()
  }

  pub fn is_empty(&self) -> bool {
    self.words.iter().all(|word| *word == 0)
  }

  pub fn ids(&self) -> impl Iterator<Item = RuntimeNameId> + '_ {
    self.words.iter().enumerate().flat_map(|(index, word)| {
      let mut word = *word;
      let base = (index * 64) as u32;
      std::iter::from_fn(move || {
        if word == 0 {
          return None;
        }
        let bit = word.trailing_zeros();
        word &= word - 1;
        Some(RuntimeNameId(base + bit))
      })
    })
  }

  pub fn union(&self, other: &Self) -> Self {
    let len = self.words.len().max(other.words.len());
    let mut bitmap = Self {
      words: SmallVec::with_capacity(len),
    };
    for index in 0..len {
      let a = self.words.get(index).copied().unwrap_or(0);
      let b = other.words.get(index).copied().unwrap_or(0);
      bitmap.words.push(a | b);
    }
    bitmap.trim();
    bitmap
  }

  pub fn intersect(&self, other: &Self) -> Self {
    let len = self.words.len().min(other.words.len());
    let mut bitmap = Self {
      words: SmallVec::with_capacity(len),
    };
    for index in 0..len {
      bitmap.words.push(self.words[index] & other.words[index]);
    }
    bitmap.trim();
    bitmap
  }

  pub fn difference(&self, other: &Self) -> Self {
    let mut bitmap = Self {
      words: SmallVec::with_capacity(self.words.len()),
    };
    for (index, word) in self.words.iter().enumerate() {
      let other = other.words.get(index).copied().unwrap_or(0);
      bitmap.words.push(word & !other);
    }
    bitmap.trim();
    bitmap
  }

  pub fn is_subset(&self, other: &Self) -> bool {
    self.words.iter().enumerate().all(|(index, word)| {
      let other = other.words.get(index).copied().unwrap_or(0);
      word & !other == 0
    })
  }

  pub fn is_superset(&self, other: &Self) -> bool {
    other.is_subset(self)
  }

  pub fn is_disjoint(&self, other: &Self) -> bool {
    self.words.iter().enumerate().all(|(index, word)| {
      let other = other.words.get(index).copied().unwrap_or(0);
      word & other == 0
    })
  }

  /// The canonical key of this bitmap: its names sorted by name and joined with
  /// `_`.
  pub fn key(&self) -> RuntimeKey {
    let inner = read_pool();
    let mut ids: SmallVec<[RuntimeNameId; 4]> = self.ids().collect();
    inner.sort_ids(&mut ids);
    match ids.len() {
      0 => RuntimeKey::default(),
      1 => RuntimeKey::new(inner.name(ids[0])),
      _ => {
        let mut key = SmolStrBuilder::new();
        for (index, id) in ids.into_iter().enumerate() {
          if index > 0 {
            key.push('_');
          }
          key.push_str(inner.name(id).as_str());
        }
        key.finish()
      }
    }
  }

  fn trim(&mut self) {
    while self.words.last() == Some(&0) {
      self.words.pop();
    }
  }
}

#[cacheable(with = AsRuntimeSpecNames)]
#[derive(Debug, Default, Clone)]
#[cfg_attr(allocative, derive(rspack_allocative::Allocative))]
pub struct RuntimeSpec {
  bits: RuntimeBitmap,
  /// Lazily built canonical key: the runtime names sorted by name and joined
  /// with `_`. Only needed when a spec is used as an external key (module
  /// hashes, cache keys, runtime ids).
  #[cfg_attr(allocative, allocative(skip))]
  key: OnceCell<RuntimeKey>,
}

impl std::fmt::Display for RuntimeSpec {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    let mut iter = self.iter();
    if let Some(first) = iter.next() {
      write!(f, "{first}")?;
    }
    for runtime in iter {
      write!(f, ",{runtime}")?;
    }
    Ok(())
  }
}

impl std::hash::Hash for RuntimeSpec {
  fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
    self.bits.hash(state);
  }
}

impl std::cmp::PartialEq for RuntimeSpec {
  fn eq(&self, other: &Self) -> bool {
    self.bits == other.bits
  }
}

impl std::cmp::Eq for RuntimeSpec {}

impl std::cmp::PartialOrd for RuntimeSpec {
  fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
    Some(self.cmp(other))
  }
}

impl std::cmp::Ord for RuntimeSpec {
  fn cmp(&self, other: &Self) -> Ordering {
    // Compare by name order, never by bit index: bit indices depend on the
    // order names were first interned, which is not deterministic.
    self.as_str().cmp(other.as_str())
  }
}

impl RspackHash for RuntimeSpec {
  fn hash(&self, state: &mut RspackHasher) {
    // Hash the canonical key so hashes stay stable across processes.
    RspackHash::hash(self.as_str(), state);
  }
}

impl RuntimeSpec {
  pub fn from_name(name: &str) -> Self {
    Self::from_id(RuntimeNamePool::intern(name))
  }

  pub fn from_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Self {
    let mut bits = RuntimeBitmap::default();
    for name in names {
      bits.insert(RuntimeNamePool::intern(name));
    }
    Self::from_bitmap(bits)
  }

  pub fn from_id(id: RuntimeNameId) -> Self {
    let mut bits = RuntimeBitmap::default();
    bits.insert(id);
    Self::from_bitmap(bits)
  }

  pub fn from_ids(ids: impl IntoIterator<Item = RuntimeNameId>) -> Self {
    let mut bits = RuntimeBitmap::default();
    for id in ids {
      bits.insert(id);
    }
    Self::from_bitmap(bits)
  }

  pub fn from_bitmap(bits: RuntimeBitmap) -> Self {
    Self {
      bits,
      key: OnceCell::new(),
    }
  }

  pub fn from_runtimes<'a>(runtimes: impl IntoIterator<Item = &'a RuntimeSpec>) -> Self {
    let mut bits = RuntimeBitmap::default();
    for runtime in runtimes {
      bits = bits.union(&runtime.bits);
    }
    Self::from_bitmap(bits)
  }

  pub fn from_entry(entry: &str, runtime: Option<&EntryRuntime>) -> Self {
    let name = match runtime {
      Some(EntryRuntime::String(s)) if !s.is_empty() => s.as_str(),
      _ => entry,
    };
    Self::from_name(name)
  }

  pub fn from_entry_options(options: &EntryOptions) -> Option<Self> {
    let name = match &options.runtime {
      Some(EntryRuntime::String(s)) if !s.is_empty() => Some(s.as_str()),
      _ => options.name.as_deref(),
    };
    name.map(Self::from_name)
  }

  pub fn bitmap(&self) -> &RuntimeBitmap {
    &self.bits
  }

  pub fn len(&self) -> usize {
    self.bits.len()
  }

  pub fn is_empty(&self) -> bool {
    self.bits.is_empty()
  }

  pub fn contains(&self, name: &str) -> bool {
    RuntimeNamePool::get(name).is_some_and(|id| self.bits.contains(id))
  }

  pub fn contains_id(&self, id: RuntimeNameId) -> bool {
    self.bits.contains(id)
  }

  /// The runtime names of this spec, ordered by name.
  pub fn iter(&self) -> impl Iterator<Item = SmolStr> + '_ {
    let inner = read_pool();
    let mut ids: SmallVec<[RuntimeNameId; 4]> = self.bits.ids().collect();
    inner.sort_ids(&mut ids);
    let names: SmallVec<[SmolStr; 4]> = ids.into_iter().map(|id| inner.name(id)).collect();
    names.into_iter()
  }

  pub fn extend(&mut self, other: &Self) {
    let len = self.bits.len();
    self.bits = self.bits.union(&other.bits);
    if self.bits.len() != len {
      self.key = OnceCell::new();
    }
  }

  pub fn union(&self, other: &Self) -> Self {
    Self::from_bitmap(self.bits.union(&other.bits))
  }

  pub fn intersect(&self, other: &Self) -> Self {
    Self::from_bitmap(self.bits.intersect(&other.bits))
  }

  pub fn difference(&self, other: &Self) -> Self {
    Self::from_bitmap(self.bits.difference(&other.bits))
  }

  pub fn subtract(&self, other: &Self) -> Self {
    self.difference(other)
  }

  pub fn is_subset(&self, other: &Self) -> bool {
    self.bits.is_subset(&other.bits)
  }

  pub fn is_superset(&self, other: &Self) -> bool {
    other.is_subset(self)
  }

  pub fn is_disjoint(&self, other: &Self) -> bool {
    self.bits.is_disjoint(&other.bits)
  }

  pub fn as_str(&self) -> &str {
    self.key.get_or_init(|| self.bits.key()).as_str()
  }
}

impl FromIterator<SmolStr> for RuntimeSpec {
  fn from_iter<T: IntoIterator<Item = SmolStr>>(iter: T) -> Self {
    let mut bits = RuntimeBitmap::default();
    for name in iter {
      bits.insert(RuntimeNamePool::intern(name.as_str()));
    }
    Self::from_bitmap(bits)
  }
}

impl<'a> FromIterator<&'a str> for RuntimeSpec {
  fn from_iter<T: IntoIterator<Item = &'a str>>(iter: T) -> Self {
    Self::from_names(iter)
  }
}

/// The on-disk representation of a [`RuntimeSpec`]: its runtime names, sorted.
///
/// Names (not bit indices) are persisted so cache entries stay valid when the
/// pool has assigned different ids in another process.
pub struct AsRuntimeSpecNames;

impl ArchiveWith<RuntimeSpec> for AsRuntimeSpecNames {
  type Archived = ArchivedVec<ArchivedString>;
  type Resolver = VecResolver;

  fn resolve_with(field: &RuntimeSpec, resolver: Self::Resolver, out: Place<Self::Archived>) {
    ArchivedVec::resolve_from_len(field.len(), resolver, out);
  }
}

impl<S> SerializeWith<RuntimeSpec, S> for AsRuntimeSpecNames
where
  S: Fallible + Allocator + Writer + ?Sized,
  S::Error: Source,
{
  fn serialize_with(field: &RuntimeSpec, serializer: &mut S) -> Result<Self::Resolver, S::Error> {
    let names: Vec<String> = field.iter().map(|name| name.to_string()).collect();
    ArchivedVec::serialize_from_slice(&names, serializer)
  }
}

impl<D> DeserializeWith<ArchivedVec<ArchivedString>, RuntimeSpec, D> for AsRuntimeSpecNames
where
  D: Fallible<Error = CacheableError> + ?Sized,
{
  fn deserialize_with(
    field: &ArchivedVec<ArchivedString>,
    _deserializer: &mut D,
  ) -> Result<RuntimeSpec, D::Error> {
    Ok(RuntimeSpec::from_names(
      field.iter().map(|name| name.as_str()),
    ))
  }
}

pub type RuntimeKey = SmolStr;

pub type RuntimeKeyMap<T> = FxHashMap<RuntimeKey, T>;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeMode {
  #[default]
  Empty = 0,
  SingleEntry = 1,
  Map = 2,
}

pub fn is_runtime_equal(a: &RuntimeSpec, b: &RuntimeSpec) -> bool {
  a == b
}

#[cacheable]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeCondition {
  Boolean(bool),
  Spec(RuntimeSpec),
}

impl rspack_hash::RspackHash for RuntimeCondition {
  fn hash(&self, state: &mut RspackHasher) {
    match self {
      RuntimeCondition::Boolean(value) => RspackHash::hash(value, state),
      RuntimeCondition::Spec(spec) => RspackHash::hash(spec, state),
    }
  }
}

impl RuntimeCondition {
  pub fn as_spec(&self) -> Option<&RuntimeSpec> {
    if let Self::Spec(v) = self {
      Some(v)
    } else {
      None
    }
  }

  pub fn as_spec_mut(&mut self) -> Option<&mut RuntimeSpec> {
    if let Self::Spec(v) = self {
      Some(v)
    } else {
      None
    }
  }
}

pub fn merge_runtime(a: &RuntimeSpec, b: &RuntimeSpec) -> RuntimeSpec {
  a.union(b)
}

pub fn filter_runtime(
  runtime: Option<&RuntimeSpec>,
  filter: impl Fn(Option<&RuntimeSpec>) -> bool,
) -> RuntimeCondition {
  match runtime {
    None => RuntimeCondition::Boolean(filter(None)),
    Some(runtime) if runtime.len() == 1 => RuntimeCondition::Boolean(filter(Some(runtime))),
    Some(runtime) => {
      let mut some = false;
      let mut every = true;
      let mut result = RuntimeBitmap::default();

      for id in runtime.bits.ids() {
        let cur = RuntimeSpec::from_id(id);
        let v = filter(Some(&cur));
        if v {
          some = true;
          result.insert(id);
        } else {
          every = false;
        }
      }

      if !some {
        RuntimeCondition::Boolean(false)
      } else if every {
        RuntimeCondition::Boolean(true)
      } else {
        RuntimeCondition::Spec(RuntimeSpec::from_bitmap(result))
      }
    }
  }
}

/// assert the runtime condition is not `False`
pub fn merge_runtime_condition_non_false(
  a: &RuntimeCondition,
  b: &RuntimeCondition,
  runtime: Option<&RuntimeSpec>,
) -> RuntimeCondition {
  let merged = match (a, b) {
    (RuntimeCondition::Boolean(true), _) => return RuntimeCondition::Boolean(true),
    (RuntimeCondition::Boolean(false), _) => unreachable!(),
    (_, RuntimeCondition::Boolean(false)) => unreachable!(),
    (RuntimeCondition::Spec(_), RuntimeCondition::Boolean(true)) => {
      return RuntimeCondition::Boolean(true);
    }
    (RuntimeCondition::Spec(a), RuntimeCondition::Spec(b)) => merge_runtime(a, b),
  };
  if runtime.map_or_default(|spec| spec.len()) == merged.len() {
    return RuntimeCondition::Boolean(true);
  }
  RuntimeCondition::Spec(merged)
}

pub fn merge_runtime_condition(
  a: &RuntimeCondition,
  b: &RuntimeCondition,
  runtime: Option<&RuntimeSpec>,
) -> RuntimeCondition {
  let merged = match (a, b) {
    (RuntimeCondition::Boolean(false), _) => return b.clone(),
    (_, RuntimeCondition::Boolean(false)) => return a.clone(),
    (_, RuntimeCondition::Boolean(true)) | (RuntimeCondition::Boolean(true), _) => {
      return RuntimeCondition::Boolean(true);
    }
    (RuntimeCondition::Spec(a), RuntimeCondition::Spec(b)) => merge_runtime(a, b),
  };
  if runtime.map_or_default(|spec| spec.len()) == merged.len() {
    return RuntimeCondition::Boolean(true);
  }
  RuntimeCondition::Spec(merged)
}

pub fn subtract_runtime_condition(
  a: &RuntimeCondition,
  b: &RuntimeCondition,
  runtime: Option<&RuntimeSpec>,
) -> RuntimeCondition {
  let merged = match (a, b) {
    (_, RuntimeCondition::Boolean(true)) => return RuntimeCondition::Boolean(false),
    (_, RuntimeCondition::Boolean(false)) => return a.clone(),
    (RuntimeCondition::Boolean(false), _) => return RuntimeCondition::Boolean(false),
    (RuntimeCondition::Spec(a), RuntimeCondition::Spec(b)) => a.difference(b),
    (RuntimeCondition::Boolean(true), RuntimeCondition::Spec(b)) => {
      if let Some(a) = runtime {
        a.difference(b)
      } else {
        RuntimeSpec::default()
      }
    }
  };
  if merged.is_empty() {
    return RuntimeCondition::Boolean(false);
  }
  RuntimeCondition::Spec(merged)
}

pub fn get_runtime_key(runtime: &RuntimeSpec) -> &RuntimeKey {
  runtime.key.get_or_init(|| runtime.bits.key())
}

pub fn compare_runtime(a: &RuntimeSpec, b: &RuntimeSpec) -> Ordering {
  a.as_str().cmp(b.as_str())
}

#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct RuntimeSpecMap<T> {
  pub mode: RuntimeMode,
  pub map: FxHashMap<RuntimeBitmap, T>,
  pub single_runtime: Option<RuntimeSpec>,
  pub single_value: Option<T>,
}

impl<T> RuntimeSpecMap<T> {
  pub fn new() -> Self {
    Self {
      mode: RuntimeMode::Empty,
      map: Default::default(),
      single_runtime: None,
      single_value: None,
    }
  }

  pub fn size(&self) -> usize {
    let mode = self.mode as usize;

    if mode <= 1 { mode } else { self.map.len() }
  }

  pub fn get(&self, runtime: &RuntimeSpec) -> Option<&T> {
    match self.mode {
      RuntimeMode::Empty => None,
      RuntimeMode::SingleEntry => {
        if let Some(single_runtime) = self.single_runtime.as_ref()
          && is_runtime_equal(single_runtime, runtime)
        {
          self.single_value.as_ref()
        } else {
          None
        }
      }
      RuntimeMode::Map => self.map.get(runtime.bitmap()),
    }
  }

  pub fn get_mut(&mut self, runtime: &RuntimeSpec) -> Option<&mut T> {
    match self.mode {
      RuntimeMode::Empty => None,
      RuntimeMode::SingleEntry => {
        if let Some(single_runtime) = self.single_runtime.as_ref()
          && is_runtime_equal(single_runtime, runtime)
        {
          self.single_value.as_mut()
        } else {
          None
        }
      }
      RuntimeMode::Map => self.map.get_mut(runtime.bitmap()),
    }
  }

  pub fn set(&mut self, runtime: RuntimeSpec, value: T) {
    match self.mode {
      RuntimeMode::Empty => {
        self.mode = RuntimeMode::SingleEntry;
        self.single_runtime = Some(runtime);
        self.single_value = Some(value);
      }
      RuntimeMode::SingleEntry => {
        if let Some(single_runtime) = self.single_runtime.as_ref()
          && is_runtime_equal(single_runtime, &runtime)
        {
          self.single_value = Some(value);
        } else {
          self.mode = RuntimeMode::Map;

          let single_runtime = self
            .single_runtime
            .take()
            .expect("Expected single runtime exists");
          let single_value = self
            .single_value
            .take()
            .expect("Expected single value exists");

          self
            .map
            .insert(single_runtime.bitmap().clone(), single_value);
          self.map.insert(runtime.bitmap().clone(), value);
        }
      }
      RuntimeMode::Map => {
        self.map.insert(runtime.bitmap().clone(), value);
      }
    }
  }

  pub fn values(&self) -> RuntimeSpecMapValues<'_, T> {
    match self.mode {
      RuntimeMode::Empty => RuntimeSpecMapValues::Empty,
      RuntimeMode::SingleEntry => RuntimeSpecMapValues::SingleEntry(self.single_value.iter()),
      RuntimeMode::Map => RuntimeSpecMapValues::Map(self.map.values()),
    }
  }
}

pub enum RuntimeSpecMapValues<'a, T> {
  Empty,
  SingleEntry(std::option::Iter<'a, T>),
  Map(hash_map::Values<'a, RuntimeBitmap, T>),
}

impl<'a, T> Iterator for RuntimeSpecMapValues<'a, T> {
  type Item = &'a T;

  fn next(&mut self) -> Option<Self::Item> {
    match self {
      RuntimeSpecMapValues::Empty => None,
      RuntimeSpecMapValues::SingleEntry(i) => i.next(),
      RuntimeSpecMapValues::Map(i) => i.next(),
    }
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    match self {
      RuntimeSpecMapValues::Empty => (0, Some(0)),
      RuntimeSpecMapValues::SingleEntry(i) => i.size_hint(),
      RuntimeSpecMapValues::Map(i) => i.size_hint(),
    }
  }
}

#[derive(Default, Debug)]
pub struct RuntimeSpecSet {
  map: FxHashMap<RuntimeBitmap, RuntimeSpec>,
}

impl RuntimeSpecSet {
  pub fn set(&mut self, runtime: RuntimeSpec) {
    self.map.insert(runtime.bitmap().clone(), runtime);
  }

  pub fn contains(&self, runtime: &RuntimeSpec) -> bool {
    self.map.contains_key(runtime.bitmap())
  }

  pub fn values(&self) -> hash_map::Values<'_, RuntimeBitmap, RuntimeSpec> {
    self.map.values()
  }

  pub fn len(&self) -> usize {
    self.map.len()
  }

  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }
}
