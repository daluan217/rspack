use std::{
  cmp::Ordering,
  collections::hash_map,
  hash::Hash,
  sync::{
    Arc,
    atomic::{AtomicU32, Ordering as AtomicOrdering},
  },
};

use arc_swap::ArcSwapOption;
use dashmap::mapref::entry::Entry as DashEntry;
use once_cell::sync::OnceCell;
use rspack_cacheable::{
  ContextGuard, Error as CacheableError, Result as CacheableResult, cacheable,
  with::{Custom, CustomConverter},
};
use rspack_hash::{RspackHash, RspackHasher};
use rspack_util::fx_hash::FxDashMap;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use smol_str::{SmolStr, SmolStrBuilder};

use crate::{EntryOptions, EntryRuntime, TinyBitSet};

/// A dense id for a runtime name, scoped to the [`RuntimeNamePool`] that handed
/// it out.
///
/// Ids never change for the lifetime of a compiler, so a [`TinyBitSet`] of ids
/// keeps its meaning across compilations, incremental rebuilds and in-memory
/// cache entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RuntimeNameId(u32);

impl RuntimeNameId {
  #[inline]
  fn index(self) -> usize {
    self.0 as usize
  }

  #[inline]
  fn from_index(index: usize) -> Self {
    Self(index as u32)
  }
}

/// The consumption-phase view of a [`RuntimeNamePool`]: an immutable snapshot
/// that resolves ids to names through a `Vec` and names to ids through a hash
/// map, so reads never touch the concurrent interner.
struct FrozenRuntimeNames {
  /// `id -> name`
  names: Vec<SmolStr>,
  /// `name -> id`
  ids: FxHashMap<SmolStr, RuntimeNameId>,
}

impl FrozenRuntimeNames {
  fn collect(collecting: &FxDashMap<SmolStr, RuntimeNameId>) -> Self {
    let mut names = vec![SmolStr::default(); collecting.len()];
    let mut ids = FxHashMap::with_capacity_and_hasher(collecting.len(), Default::default());
    for entry in collecting.iter() {
      let name = entry.key();
      let id = *entry.value();
      if let Some(slot) = names.get_mut(id.index()) {
        *slot = name.clone();
      }
      ids.insert(name.clone(), id);
    }
    Self { names, ids }
  }
}

/// The interner of runtime names owned by a compiler.
///
/// Runtime names come from the user's `entry` / `entry.runtime` configuration,
/// from `runtimeChunk`, and from a few internally synthesized names (worker
/// entries, the module executor). They are interned while the module graph and
/// the chunk graph are built and never removed, which is what makes
/// [`RuntimeNameId`] stable enough to be stored inside cached and incrementally
/// recovered [`RuntimeSpec`]s.
///
/// Interning happens in two phases:
///
/// * **Collection**: while the module graph and the chunk graph are built, names
///   are interned concurrently into a [`FxDashMap`], which only takes per-shard
///   locks.
/// * **Consumption**: [`RuntimeNamePool::freeze`] publishes an immutable
///   snapshot that resolves ids through a `Vec` and names through a hash map, so
///   reads after the collection phase are lock-free.
///
/// The snapshot is rebuilt when a name is interned after the freeze (a JS API or
/// a cache restore can still introduce one), and is dropped by
/// [`RuntimeNamePool::begin_collection`] when the next build starts.
pub struct RuntimeNamePool {
  /// `name -> id`: the collection-phase interner. Names are never removed.
  collecting: FxDashMap<SmolStr, RuntimeNameId>,
  next_id: AtomicU32,
  frozen: ArcSwapOption<FrozenRuntimeNames>,
}

impl Default for RuntimeNamePool {
  fn default() -> Self {
    Self {
      collecting: FxDashMap::default(),
      next_id: AtomicU32::new(0),
      frozen: ArcSwapOption::empty(),
    }
  }
}

impl std::fmt::Debug for RuntimeNamePool {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("RuntimeNamePool")
      .field("len", &self.collecting.len())
      .finish()
  }
}

impl RuntimeNamePool {
  pub fn new() -> Self {
    Self::default()
  }

  /// Interns `name`, returning its stable id.
  pub fn intern(&self, name: &str) -> RuntimeNameId {
    if let Some(frozen) = self.frozen.load().as_ref()
      && let Some(id) = frozen.ids.get(name)
    {
      return *id;
    }

    let id = match self.collecting.entry(SmolStr::new(name)) {
      DashEntry::Occupied(entry) => *entry.get(),
      DashEntry::Vacant(entry) => {
        let id = RuntimeNameId(self.next_id.fetch_add(1, AtomicOrdering::Relaxed));
        entry.insert(id);
        id
      }
    };

    // A name interned after the snapshot was published (JS API, cache restore)
    // is missing from it; refresh it so the lock-free view stays complete.
    if self.frozen.load().is_some() {
      self.publish();
    }

    id
  }

  /// Looks up the id of an already interned name.
  pub fn get(&self, name: &str) -> Option<RuntimeNameId> {
    if let Some(frozen) = self.frozen.load().as_ref()
      && let Some(id) = frozen.ids.get(name)
    {
      return Some(*id);
    }
    self.collecting.get(name).map(|id| *id)
  }

  /// The name of `id`.
  pub fn name(&self, id: RuntimeNameId) -> SmolStr {
    if let Some(frozen) = self.frozen.load().as_ref()
      && let Some(name) = frozen.names.get(id.index())
    {
      return name.clone();
    }
    self
      .collecting
      .iter()
      .find_map(|entry| (*entry.value() == id).then(|| entry.key().clone()))
      .unwrap_or_default()
  }

  /// How many runtime names have been interned so far.
  pub fn len(&self) -> usize {
    self.collecting.len()
  }

  pub fn is_empty(&self) -> bool {
    self.collecting.is_empty()
  }

  /// Starts a new collection phase for the build that is starting.
  pub fn begin_collection(&self) {
    self.frozen.store(None);
  }

  /// Ends the collection phase and publishes the lock-free snapshot used by the
  /// consumption phase.
  pub fn freeze(&self) {
    self.publish();
  }

  fn publish(&self) {
    self
      .frozen
      .rcu(|_| Some(Arc::new(FrozenRuntimeNames::collect(&self.collecting))));
  }

  /// The ids set in `bits`, together with their names, ordered by name.
  fn named_ids(&self, bits: &TinyBitSet) -> SmallVec<[(SmolStr, RuntimeNameId); 4]> {
    let mut named: SmallVec<[(SmolStr, RuntimeNameId); 4]> = bits
      .iter()
      .map(|index| {
        let id = RuntimeNameId::from_index(index);
        (self.name(id), id)
      })
      .collect();
    if named.len() > 1 {
      named.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    }
    named
  }

  /// The ids set in `bits`, ordered by name instead of by id.
  fn sorted_ids(&self, bits: &TinyBitSet) -> SmallVec<[RuntimeNameId; 4]> {
    self.named_ids(bits).into_iter().map(|(_, id)| id).collect()
  }

  /// The canonical key of a runtime bitmap: its names sorted by name and joined
  /// with `_`.
  fn key_of_bits(&self, bits: &TinyBitSet) -> RuntimeKey {
    let named = self.named_ids(bits);
    match named.len() {
      0 => RuntimeKey::default(),
      1 => named[0].0.clone(),
      _ => {
        let mut key = SmolStrBuilder::new();
        for (index, (name, _)) in named.iter().enumerate() {
          if index > 0 {
            key.push('_');
          }
          key.push_str(name.as_str());
        }
        key.finish()
      }
    }
  }
}

#[cacheable(with = Custom)]
#[derive(Debug, Clone)]
#[cfg_attr(allocative, derive(rspack_allocative::Allocative))]
pub struct RuntimeSpec {
  /// The pool the ids in `bits` belong to. Empty specs carry no pool because
  /// they never need to resolve a name.
  #[cfg_attr(allocative, allocative(skip))]
  pool: Option<Arc<RuntimeNamePool>>,
  bits: TinyBitSet,
  /// Lazily built canonical key: the runtime names sorted by name and joined
  /// with `_`. Only needed when a spec is used as an external key (module
  /// hashes, cache keys, runtime ids).
  #[cfg_attr(allocative, allocative(skip))]
  key: OnceCell<RuntimeKey>,
}

impl Default for RuntimeSpec {
  fn default() -> Self {
    Self {
      pool: None,
      bits: TinyBitSet::default(),
      key: OnceCell::new(),
    }
  }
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
  pub fn from_name(pool: &Arc<RuntimeNamePool>, name: &str) -> Self {
    Self::from_id(pool, pool.intern(name))
  }

  pub fn from_names<'a>(
    pool: &Arc<RuntimeNamePool>,
    names: impl IntoIterator<Item = &'a str>,
  ) -> Self {
    let mut bits = TinyBitSet::default();
    for name in names {
      bits.insert(pool.intern(name).index());
    }
    Self::from_bits(pool.clone(), bits)
  }

  pub fn from_id(pool: &Arc<RuntimeNamePool>, id: RuntimeNameId) -> Self {
    let mut bits = TinyBitSet::default();
    bits.insert(id.index());
    Self::from_bits(pool.clone(), bits)
  }

  pub fn from_ids(
    pool: &Arc<RuntimeNamePool>,
    ids: impl IntoIterator<Item = RuntimeNameId>,
  ) -> Self {
    let mut bits = TinyBitSet::default();
    for id in ids {
      bits.insert(id.index());
    }
    Self::from_bits(pool.clone(), bits)
  }

  fn from_bits(pool: Arc<RuntimeNamePool>, bits: TinyBitSet) -> Self {
    let pool = (!bits.is_empty()).then_some(pool);
    Self {
      pool,
      bits,
      key: OnceCell::new(),
    }
  }

  fn from_optional_pool(pool: Option<Arc<RuntimeNamePool>>, bits: TinyBitSet) -> Self {
    let pool = if bits.is_empty() { None } else { pool };
    Self {
      pool,
      bits,
      key: OnceCell::new(),
    }
  }

  pub fn from_runtimes<'a>(runtimes: impl IntoIterator<Item = &'a RuntimeSpec>) -> Self {
    let mut bits = TinyBitSet::default();
    let mut pool = None;
    for runtime in runtimes {
      if pool.is_none() {
        pool = runtime.pool.clone();
      }
      bits = bits.union(&runtime.bits);
    }
    Self::from_optional_pool(pool, bits)
  }

  pub fn from_entry(
    pool: &Arc<RuntimeNamePool>,
    entry: &str,
    runtime: Option<&EntryRuntime>,
  ) -> Self {
    let name = match runtime {
      Some(EntryRuntime::String(s)) if !s.is_empty() => s.as_str(),
      _ => entry,
    };
    Self::from_name(pool, name)
  }

  pub fn from_entry_options(pool: &Arc<RuntimeNamePool>, options: &EntryOptions) -> Option<Self> {
    let name = match &options.runtime {
      Some(EntryRuntime::String(s)) if !s.is_empty() => Some(s.as_str()),
      _ => options.name.as_deref(),
    };
    name.map(|name| Self::from_name(pool, name))
  }

  pub fn bits(&self) -> &TinyBitSet {
    &self.bits
  }

  /// The pool this spec resolves its ids through, if it is not empty.
  pub fn pool(&self) -> Option<&Arc<RuntimeNamePool>> {
    self.pool.as_ref()
  }

  /// The ids of this spec, ordered by id.
  ///
  /// Ids are handed out in interning order, which depends on the order modules
  /// happened to be parsed, so this order is not stable across processes. Use
  /// [`RuntimeSpec::sorted_ids`] when the order is observable.
  pub fn ids(&self) -> impl Iterator<Item = RuntimeNameId> + '_ {
    self.bits.iter().map(RuntimeNameId::from_index)
  }

  /// The ids of this spec, ordered by runtime name.
  pub fn sorted_ids(&self) -> impl Iterator<Item = RuntimeNameId> + '_ {
    let ids: SmallVec<[RuntimeNameId; 4]> = self
      .pool
      .as_deref()
      .map(|pool| pool.sorted_ids(&self.bits))
      .unwrap_or_default();
    ids.into_iter()
  }

  pub fn len(&self) -> usize {
    self.bits.len()
  }

  pub fn is_empty(&self) -> bool {
    self.bits.is_empty()
  }

  pub fn contains(&self, name: &str) -> bool {
    self
      .pool
      .as_deref()
      .and_then(|pool| pool.get(name))
      .is_some_and(|id| self.bits.contains(id.index()))
  }

  pub fn contains_id(&self, id: RuntimeNameId) -> bool {
    self.bits.contains(id.index())
  }

  /// The runtime names of this spec, ordered by name.
  pub fn iter(&self) -> impl Iterator<Item = SmolStr> + '_ {
    let names: SmallVec<[SmolStr; 4]> = self
      .pool
      .as_deref()
      .map(|pool| {
        pool
          .named_ids(&self.bits)
          .into_iter()
          .map(|(name, _)| name)
          .collect()
      })
      .unwrap_or_default();
    names.into_iter()
  }

  pub fn extend(&mut self, other: &Self) {
    if other.bits.is_empty() {
      return;
    }
    self.assert_compatible(other);
    if self.pool.is_none() {
      self.pool = other.pool.clone();
    }
    let len = self.bits.len();
    self.bits = self.bits.union(&other.bits);
    if self.bits.len() != len {
      self.key = OnceCell::new();
    }
  }

  pub fn union(&self, other: &Self) -> Self {
    self.assert_compatible(other);
    let pool = self.pool.clone().or_else(|| other.pool.clone());
    Self::from_optional_pool(pool, self.bits.union(&other.bits))
  }

  fn assert_compatible(&self, other: &Self) {
    debug_assert!(
      match (&self.pool, &other.pool) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => true,
      },
      "cannot merge runtime specs from different pools"
    );
  }

  pub fn intersect(&self, other: &Self) -> Self {
    self.assert_compatible(other);
    let pool = self.pool.clone().or_else(|| other.pool.clone());
    Self::from_optional_pool(pool, self.bits.intersect(&other.bits))
  }

  pub fn difference(&self, other: &Self) -> Self {
    self.assert_compatible(other);
    let pool = self.pool.clone().or_else(|| other.pool.clone());
    Self::from_optional_pool(pool, self.bits.difference(&other.bits))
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
    self.key().as_str()
  }

  fn key(&self) -> &RuntimeKey {
    self.key.get_or_init(|| match self.pool.as_deref() {
      Some(pool) => pool.key_of_bits(&self.bits),
      None => RuntimeKey::default(),
    })
  }
}

/// The on-disk representation of a [`RuntimeSpec`] is its runtime names, sorted.
///
/// Names (not bit indices) are persisted so cache entries stay valid when a
/// compiler's pool has assigned different ids in another process. The pool is
/// read from the cacheable context, which is the one the current compiler
/// registered.
impl CustomConverter for RuntimeSpec {
  type Target = Vec<String>;

  fn serialize(&self, _guard: &ContextGuard) -> CacheableResult<Self::Target> {
    Ok(self.iter().map(|name| name.to_string()).collect())
  }

  fn deserialize(data: Self::Target, guard: &ContextGuard) -> CacheableResult<Self> {
    let pool = crate::cache::runtime_name_pool_of(guard).ok_or(CacheableError::NoContext)?;
    Ok(RuntimeSpec::from_names(
      pool,
      data.iter().map(String::as_str),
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
      let mut result = TinyBitSet::default();
      let pool = runtime
        .pool
        .clone()
        .expect("a non-empty runtime spec has a pool");

      for id in runtime.ids() {
        let cur = RuntimeSpec::from_id(&pool, id);
        let v = filter(Some(&cur));
        if v {
          some = true;
          result.insert(id.index());
        } else {
          every = false;
        }
      }

      if !some {
        RuntimeCondition::Boolean(false)
      } else if every {
        RuntimeCondition::Boolean(true)
      } else {
        RuntimeCondition::Spec(RuntimeSpec::from_bits(pool, result))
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
  runtime.key()
}

pub fn compare_runtime(a: &RuntimeSpec, b: &RuntimeSpec) -> Ordering {
  a.as_str().cmp(b.as_str())
}

#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct RuntimeSpecMap<T> {
  pub mode: RuntimeMode,
  pub map: FxHashMap<RuntimeSpec, T>,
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
      RuntimeMode::Map => self.map.get(runtime),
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
      RuntimeMode::Map => self.map.get_mut(runtime),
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

          self.map.insert(single_runtime, single_value);
          self.map.insert(runtime, value);
        }
      }
      RuntimeMode::Map => {
        self.map.insert(runtime, value);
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
  Map(hash_map::Values<'a, RuntimeSpec, T>),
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
  map: FxHashMap<TinyBitSet, RuntimeSpec>,
}

impl RuntimeSpecSet {
  pub fn set(&mut self, runtime: RuntimeSpec) {
    self.map.insert(runtime.bits().clone(), runtime);
  }

  pub fn contains(&self, runtime: &RuntimeSpec) -> bool {
    self.map.contains_key(runtime.bits())
  }

  pub fn values(&self) -> hash_map::Values<'_, TinyBitSet, RuntimeSpec> {
    self.map.values()
  }

  pub fn len(&self) -> usize {
    self.map.len()
  }

  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn runtime_names_are_ordered_by_name() {
    let pool = Arc::new(RuntimeNamePool::new());
    // Intern the names out of alphabetical order: iteration must not depend on
    // the order the pool handed out ids.
    let spec = RuntimeSpec::from_names(&pool, ["runtime_c", "runtime_a", "runtime_b"]);

    let names: Vec<SmolStr> = spec.iter().collect();
    assert_eq!(
      names,
      ["runtime_a", "runtime_b", "runtime_c"].map(SmolStr::new)
    );

    // `sorted_ids` follows the same order as `iter`.
    let sorted_ids: Vec<RuntimeNameId> = spec.sorted_ids().collect();
    assert_eq!(
      sorted_ids,
      names
        .iter()
        .map(|name| pool.get(name).expect("interned"))
        .collect::<Vec<_>>()
    );
  }

  #[test]
  fn frozen_pool_serves_reads_and_late_interns() {
    let pool = Arc::new(RuntimeNamePool::new());
    let spec = RuntimeSpec::from_names(&pool, ["b", "a"]);
    pool.freeze();
    assert_eq!(spec.as_str(), "a_b");
    assert!(spec.contains("a"));
    assert!(!spec.contains("c"));
    assert_eq!(pool.name(pool.intern("a")), "a");

    // Interning after the freeze still works and keeps the snapshot complete.
    let other = RuntimeSpec::from_names(&pool, ["c"]);
    assert_eq!(other.as_str(), "c");
    assert_eq!(pool.get("c"), Some(pool.intern("c")));

    // A new collection phase drops the snapshot but keeps ids stable.
    pool.begin_collection();
    assert_eq!(pool.name(pool.intern("a")), "a");
    assert_eq!(spec.as_str(), "a_b");
  }

  #[test]
  fn cacheable_roundtrip_interns_into_the_context_pool() {
    let pool = Arc::new(RuntimeNamePool::new());
    let spec = RuntimeSpec::from_names(&pool, ["b", "a"]);

    let codec = crate::cache::CacheCodec::new(None, Some(pool.clone()));
    let bytes = codec.encode(&spec).expect("encode");
    let restored: RuntimeSpec = codec.decode(&bytes).expect("decode");
    assert_eq!(restored, spec);
    assert_eq!(restored.as_str(), "a_b");
    assert!(
      restored
        .pool()
        .is_some_and(|other| Arc::ptr_eq(other, &pool))
    );

    // Without a pool in the context the runtime names cannot be interned.
    let codec = crate::cache::CacheCodec::new(None, None);
    assert!(codec.decode::<RuntimeSpec>(&bytes).is_err());
  }
}
