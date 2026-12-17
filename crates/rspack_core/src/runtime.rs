use std::{
  cmp::Ordering,
  collections::hash_map,
  hash::Hash,
  sync::{
    Arc,
    atomic::{AtomicU32, Ordering as AtomicOrdering},
  },
};

use arc_swap::ArcSwap;
use dashmap::mapref::entry::Entry as DashEntry;
use once_cell::sync::OnceCell;
use rspack_cacheable::{
  ContextGuard, Error as CacheableError, Result as CacheableResult, cacheable,
  with::{Custom, CustomConverter},
};
use rspack_hash::{RspackHash, RspackHasher};
use rspack_util::fx_hash::{FxDashMap, FxIndexMap};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use smol_str::{SmolStr, SmolStrBuilder};

use crate::{EntryOptions, EntryRuntime, TinyBitSet};

/// A dense id for a runtime name, scoped to the [`RuntimeNames`] that handed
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

/// The collection-phase interner of runtime names.
///
/// Names are interned concurrently into a [`FxDashMap`], which only takes
/// per-shard locks, while the module graph and the chunk graph are built.
/// [`RuntimeNameInterner::freeze`] turns the interner into the immutable
/// [`FrozenRuntimeNameInterner`] snapshot the consumption phase reads from, so
/// the concurrent interner only exists while a build is collecting names.
pub struct RuntimeNameInterner {
  /// `name -> id`. Names are never removed, so ids stay valid for the lifetime
  /// of the compiler.
  names: FxDashMap<SmolStr, RuntimeNameId>,
  next_id: AtomicU32,
}

impl Default for RuntimeNameInterner {
  fn default() -> Self {
    Self {
      names: FxDashMap::default(),
      next_id: AtomicU32::new(0),
    }
  }
}

impl RuntimeNameInterner {
  fn intern(&self, name: &str) -> RuntimeNameId {
    match self.names.entry(SmolStr::new(name)) {
      DashEntry::Occupied(entry) => *entry.get(),
      DashEntry::Vacant(entry) => {
        let id = RuntimeNameId(self.next_id.fetch_add(1, AtomicOrdering::Relaxed));
        entry.insert(id);
        id
      }
    }
  }

  fn get(&self, name: &str) -> Option<RuntimeNameId> {
    self.names.get(name).map(|id| *id)
  }

  fn name(&self, id: RuntimeNameId) -> SmolStr {
    self
      .names
      .iter()
      .find_map(|entry| (*entry.value() == id).then(|| entry.key().clone()))
      .unwrap_or_default()
  }

  /// Ends the collection phase: snapshots the names into an index map whose
  /// position *is* the id.
  fn freeze(&self) -> FrozenRuntimeNameInterner {
    let mut ordered = vec![SmolStr::default(); self.names.len()];
    for entry in self.names.iter() {
      if let Some(slot) = ordered.get_mut(entry.value().index()) {
        *slot = entry.key().clone();
      }
    }
    let mut names = FxIndexMap::with_capacity_and_hasher(ordered.len(), Default::default());
    for (index, name) in ordered.into_iter().enumerate() {
      names.insert(name, RuntimeNameId::from_index(index));
    }
    FrozenRuntimeNameInterner { names }
  }

  /// Starts a new collection phase from a frozen snapshot. Ids are kept, so
  /// runtime specs of incremental artifacts stay valid across rebuilds.
  fn thaw(frozen: &FrozenRuntimeNameInterner) -> Self {
    let names = FxDashMap::with_capacity_and_hasher(frozen.names.len(), Default::default());
    for (index, name) in frozen.names.keys().enumerate() {
      names.insert(name.clone(), RuntimeNameId::from_index(index));
    }
    Self {
      names,
      next_id: AtomicU32::new(frozen.names.len() as u32),
    }
  }
}

/// The consumption-phase view of the runtime names: an immutable snapshot that
/// resolves ids to names by position and names to ids by lookup, so reads never
/// touch a concurrent structure and every name is stored once.
pub struct FrozenRuntimeNameInterner {
  /// `name -> id`, with the position inside the index map being the id.
  names: FxIndexMap<SmolStr, RuntimeNameId>,
}

impl FrozenRuntimeNameInterner {
  fn name(&self, id: RuntimeNameId) -> SmolStr {
    self
      .names
      .get_index(id.index())
      .map(|(name, _)| name.clone())
      .unwrap_or_default()
  }

  fn get(&self, name: &str) -> Option<RuntimeNameId> {
    self.names.get(name).copied()
  }

  /// A copy of this snapshot with `name` interned, used for names that show up
  /// after the collection phase (a JS API or a cache restore can add one).
  fn with_interned(&self, name: &str) -> Self {
    let mut names = self.names.clone();
    if !names.contains_key(name) {
      let id = RuntimeNameId::from_index(names.len());
      names.insert(SmolStr::new(name), id);
    }
    Self { names }
  }
}

/// What a [`RuntimeNames`] handle currently points at.
enum RuntimeNamePhase {
  Collecting(RuntimeNameInterner),
  Frozen(FrozenRuntimeNameInterner),
}

/// The runtime names of one compiler, in whichever phase it currently is.
///
/// Runtime names come from the user's `entry` / `entry.runtime` configuration,
/// from `runtimeChunk`, and from a few internally synthesized names (worker
/// entries, the module executor). They are interned while the module graph and
/// the chunk graph are built and never removed, which is what makes
/// [`RuntimeNameId`] stable enough to be stored inside cached and incrementally
/// recovered [`RuntimeSpec`]s.
///
/// The handle is shared by the compiler, its compilations and every
/// [`RuntimeSpec`], and switches between two phases:
///
/// * **Collection**: [`RuntimeNames::begin_collection`] points it at a
///   [`RuntimeNameInterner`], which interns names concurrently while the module
///   graph and the chunk graph are built.
/// * **Consumption**: [`RuntimeNames::freeze`] replaces the interner with a
///   [`FrozenRuntimeNameInterner`] snapshot, so reads during codegen, hashing and
///   rendering are lock-free.
///
/// The switch goes through an atomic pointer, so a rebuild can thaw the
/// snapshot back into the concurrent interner while specs of the previous build
/// keep resolving their ids through the same handle. A name interned during the
/// consumption phase (a JS API or a cache restore can introduce one) publishes a
/// new snapshot that includes it.
pub struct RuntimeNames {
  phase: ArcSwap<RuntimeNamePhase>,
}

impl Default for RuntimeNames {
  fn default() -> Self {
    Self {
      phase: ArcSwap::from_pointee(RuntimeNamePhase::Collecting(RuntimeNameInterner::default())),
    }
  }
}

impl std::fmt::Debug for RuntimeNames {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match &**self.phase.load() {
      RuntimeNamePhase::Collecting(interner) => f
        .debug_tuple("RuntimeNameInterner")
        .field(&interner.names.len())
        .finish(),
      RuntimeNamePhase::Frozen(frozen) => f
        .debug_tuple("FrozenRuntimeNameInterner")
        .field(&frozen.names.len())
        .finish(),
    }
  }
}

impl RuntimeNames {
  pub fn new() -> Self {
    Self::default()
  }

  /// Interns `name`, returning its stable id.
  pub fn intern(&self, name: &str) -> RuntimeNameId {
    loop {
      let phase = self.phase.load();
      match &**phase {
        RuntimeNamePhase::Collecting(interner) => return interner.intern(name),
        RuntimeNamePhase::Frozen(frozen) => {
          if let Some(id) = frozen.get(name) {
            return id;
          }
        }
      }
      drop(phase);
      // A name interned after the freeze is missing from the snapshot; publish
      // a new snapshot that includes it.
      self.phase.rcu(|phase| match &**phase {
        RuntimeNamePhase::Frozen(frozen) if frozen.get(name).is_none() => {
          Arc::new(RuntimeNamePhase::Frozen(frozen.with_interned(name)))
        }
        _ => phase.clone(),
      });
    }
  }

  /// Looks up the id of an already interned name.
  pub fn get(&self, name: &str) -> Option<RuntimeNameId> {
    match &**self.phase.load() {
      RuntimeNamePhase::Collecting(interner) => interner.get(name),
      RuntimeNamePhase::Frozen(frozen) => frozen.get(name),
    }
  }

  /// The name of `id`.
  pub fn name(&self, id: RuntimeNameId) -> SmolStr {
    match &**self.phase.load() {
      RuntimeNamePhase::Collecting(interner) => interner.name(id),
      RuntimeNamePhase::Frozen(frozen) => frozen.name(id),
    }
  }

  /// Starts a new collection phase for the build that is starting.
  pub fn begin_collection(&self) {
    self.phase.rcu(|phase| match &**phase {
      RuntimeNamePhase::Collecting(_) => phase.clone(),
      RuntimeNamePhase::Frozen(frozen) => Arc::new(RuntimeNamePhase::Collecting(
        RuntimeNameInterner::thaw(frozen),
      )),
    });
  }

  /// Ends the collection phase and publishes the snapshot the consumption
  /// phase reads from.
  pub fn freeze(&self) {
    self.phase.rcu(|phase| match &**phase {
      RuntimeNamePhase::Frozen(_) => phase.clone(),
      RuntimeNamePhase::Collecting(interner) => {
        Arc::new(RuntimeNamePhase::Frozen(interner.freeze()))
      }
    });
  }

  /// The ids set in `bits`, together with their names, ordered by name.
  fn named_ids(&self, bits: &TinyBitSet) -> SmallVec<[(SmolStr, RuntimeNameId); 4]> {
    let phase = self.phase.load();
    let mut named: SmallVec<[(SmolStr, RuntimeNameId); 4]> = bits
      .iter()
      .map(|index| {
        let id = RuntimeNameId::from_index(index);
        let name = match &**phase {
          RuntimeNamePhase::Collecting(interner) => interner.name(id),
          RuntimeNamePhase::Frozen(frozen) => frozen.name(id),
        };
        (name, id)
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
  /// The runtime names the ids in `bits` belong to. Empty specs carry none
  /// because they never need to resolve a name.
  #[cfg_attr(allocative, allocative(skip))]
  runtime_names: Option<Arc<RuntimeNames>>,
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
      runtime_names: None,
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
  pub fn from_name(runtime_names: &Arc<RuntimeNames>, name: &str) -> Self {
    Self::from_id(runtime_names, runtime_names.intern(name))
  }

  pub fn from_names<'a>(
    runtime_names: &Arc<RuntimeNames>,
    names: impl IntoIterator<Item = &'a str>,
  ) -> Self {
    let mut bits = TinyBitSet::default();
    for name in names {
      bits.insert(runtime_names.intern(name).index());
    }
    Self::from_bits(runtime_names.clone(), bits)
  }

  pub fn from_id(runtime_names: &Arc<RuntimeNames>, id: RuntimeNameId) -> Self {
    let mut bits = TinyBitSet::default();
    bits.insert(id.index());
    Self::from_bits(runtime_names.clone(), bits)
  }

  pub fn from_ids(
    runtime_names: &Arc<RuntimeNames>,
    ids: impl IntoIterator<Item = RuntimeNameId>,
  ) -> Self {
    let mut bits = TinyBitSet::default();
    for id in ids {
      bits.insert(id.index());
    }
    Self::from_bits(runtime_names.clone(), bits)
  }

  fn from_bits(runtime_names: Arc<RuntimeNames>, bits: TinyBitSet) -> Self {
    let runtime_names = (!bits.is_empty()).then_some(runtime_names);
    Self {
      runtime_names,
      bits,
      key: OnceCell::new(),
    }
  }

  fn from_optional_names(runtime_names: Option<Arc<RuntimeNames>>, bits: TinyBitSet) -> Self {
    let runtime_names = if bits.is_empty() { None } else { runtime_names };
    Self {
      runtime_names,
      bits,
      key: OnceCell::new(),
    }
  }

  pub fn from_runtimes<'a>(runtimes: impl IntoIterator<Item = &'a RuntimeSpec>) -> Self {
    let mut bits = TinyBitSet::default();
    let mut runtime_names = None;
    for runtime in runtimes {
      if runtime_names.is_none() {
        runtime_names = runtime.runtime_names.clone();
      }
      bits = bits.union(&runtime.bits);
    }
    Self::from_optional_names(runtime_names, bits)
  }

  pub fn from_entry(
    runtime_names: &Arc<RuntimeNames>,
    entry: &str,
    runtime: Option<&EntryRuntime>,
  ) -> Self {
    let name = match runtime {
      Some(EntryRuntime::String(s)) if !s.is_empty() => s.as_str(),
      _ => entry,
    };
    Self::from_name(runtime_names, name)
  }

  pub fn from_entry_options(
    runtime_names: &Arc<RuntimeNames>,
    options: &EntryOptions,
  ) -> Option<Self> {
    let name = match &options.runtime {
      Some(EntryRuntime::String(s)) if !s.is_empty() => Some(s.as_str()),
      _ => options.name.as_deref(),
    };
    name.map(|name| Self::from_name(runtime_names, name))
  }

  pub fn bits(&self) -> &TinyBitSet {
    &self.bits
  }

  /// The runtime names this spec resolves its ids through, if it is not empty.
  pub fn runtime_names(&self) -> Option<&Arc<RuntimeNames>> {
    self.runtime_names.as_ref()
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
      .runtime_names
      .as_deref()
      .map(|runtime_names| runtime_names.sorted_ids(&self.bits))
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
      .runtime_names
      .as_deref()
      .and_then(|runtime_names| runtime_names.get(name))
      .is_some_and(|id| self.bits.contains(id.index()))
  }

  pub fn contains_id(&self, id: RuntimeNameId) -> bool {
    self.bits.contains(id.index())
  }

  /// The runtime names of this spec, ordered by name.
  pub fn iter(&self) -> impl Iterator<Item = SmolStr> + '_ {
    let names: SmallVec<[SmolStr; 4]> = self
      .runtime_names
      .as_deref()
      .map(|runtime_names| {
        runtime_names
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
    if self.runtime_names.is_none() {
      self.runtime_names = other.runtime_names.clone();
    }
    let len = self.bits.len();
    self.bits = self.bits.union(&other.bits);
    if self.bits.len() != len {
      self.key = OnceCell::new();
    }
  }

  pub fn union(&self, other: &Self) -> Self {
    self.assert_compatible(other);
    let runtime_names = self
      .runtime_names
      .clone()
      .or_else(|| other.runtime_names.clone());
    Self::from_optional_names(runtime_names, self.bits.union(&other.bits))
  }

  fn assert_compatible(&self, other: &Self) {
    debug_assert!(
      match (&self.runtime_names, &other.runtime_names) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => true,
      },
      "cannot merge runtime specs from different compilers"
    );
  }

  pub fn intersect(&self, other: &Self) -> Self {
    self.assert_compatible(other);
    let runtime_names = self
      .runtime_names
      .clone()
      .or_else(|| other.runtime_names.clone());
    Self::from_optional_names(runtime_names, self.bits.intersect(&other.bits))
  }

  pub fn difference(&self, other: &Self) -> Self {
    self.assert_compatible(other);
    let runtime_names = self
      .runtime_names
      .clone()
      .or_else(|| other.runtime_names.clone());
    Self::from_optional_names(runtime_names, self.bits.difference(&other.bits))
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
    self
      .key
      .get_or_init(|| match self.runtime_names.as_deref() {
        Some(runtime_names) => runtime_names.key_of_bits(&self.bits),
        None => RuntimeKey::default(),
      })
  }
}

/// The on-disk representation of a [`RuntimeSpec`] is its runtime names, sorted.
///
/// Names (not bit indices) are persisted so cache entries stay valid when a
/// compiler has assigned different ids in another process. The runtime names
/// are read from the cacheable context, which is the one the current compiler
/// registered.
impl CustomConverter for RuntimeSpec {
  type Target = Vec<String>;

  fn serialize(&self, _guard: &ContextGuard) -> CacheableResult<Self::Target> {
    Ok(self.iter().map(|name| name.to_string()).collect())
  }

  fn deserialize(data: Self::Target, guard: &ContextGuard) -> CacheableResult<Self> {
    let runtime_names = crate::cache::runtime_names_of(guard).ok_or(CacheableError::NoContext)?;
    Ok(RuntimeSpec::from_names(
      runtime_names,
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
      let runtime_names = runtime
        .runtime_names
        .clone()
        .expect("a non-empty runtime spec has runtime names");

      for id in runtime.ids() {
        let cur = RuntimeSpec::from_id(&runtime_names, id);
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
        RuntimeCondition::Spec(RuntimeSpec::from_bits(runtime_names, result))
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
    let runtime_names = Arc::new(RuntimeNames::new());
    // Intern the names out of alphabetical order: iteration must not depend on
    // the order the names were interned in.
    let spec = RuntimeSpec::from_names(&runtime_names, ["runtime_c", "runtime_a", "runtime_b"]);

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
        .map(|name| runtime_names.get(name).expect("interned"))
        .collect::<Vec<_>>()
    );
  }

  #[test]
  fn phases_switch_between_interner_and_frozen_names() {
    let runtime_names = Arc::new(RuntimeNames::new());
    let spec = RuntimeSpec::from_names(&runtime_names, ["b", "a"]);
    assert!(matches!(
      &**runtime_names.phase.load(),
      RuntimeNamePhase::Collecting(_)
    ));

    runtime_names.freeze();
    assert!(matches!(
      &**runtime_names.phase.load(),
      RuntimeNamePhase::Frozen(_)
    ));
    assert_eq!(spec.as_str(), "a_b");
    assert!(spec.contains("a"));
    assert!(!spec.contains("c"));
    assert_eq!(runtime_names.name(runtime_names.intern("a")), "a");

    // A name interned after the freeze publishes a new snapshot.
    let other = RuntimeSpec::from_names(&runtime_names, ["c"]);
    assert_eq!(other.as_str(), "c");
    assert_eq!(runtime_names.get("c"), Some(runtime_names.intern("c")));
    assert!(matches!(
      &**runtime_names.phase.load(),
      RuntimeNamePhase::Frozen(_)
    ));

    // A new collection phase thaws the snapshot back into the concurrent
    // interner but keeps ids stable.
    runtime_names.begin_collection();
    assert!(matches!(
      &**runtime_names.phase.load(),
      RuntimeNamePhase::Collecting(_)
    ));
    assert_eq!(runtime_names.name(runtime_names.intern("a")), "a");
    assert_eq!(spec.as_str(), "a_b");
  }

  #[test]
  fn cacheable_roundtrip_interns_into_the_context_names() {
    let runtime_names = Arc::new(RuntimeNames::new());
    let spec = RuntimeSpec::from_names(&runtime_names, ["b", "a"]);

    let codec = crate::cache::CacheCodec::new(None, Some(runtime_names.clone()));
    let bytes = codec.encode(&spec).expect("encode");
    let restored: RuntimeSpec = codec.decode(&bytes).expect("decode");
    assert_eq!(restored, spec);
    assert_eq!(restored.as_str(), "a_b");
    assert!(
      restored
        .runtime_names()
        .is_some_and(|other| Arc::ptr_eq(other, &runtime_names))
    );

    // Without runtime names in the context the names cannot be interned.
    let codec = crate::cache::CacheCodec::new(None, None);
    assert!(codec.decode::<RuntimeSpec>(&bytes).is_err());
  }
}
