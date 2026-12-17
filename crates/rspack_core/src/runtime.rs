use std::{
  cmp::Ordering,
  collections::hash_map,
  hash::Hash,
  sync::{
    Arc, PoisonError, RwLock,
    atomic::{AtomicU32, AtomicUsize, Ordering as AtomicOrdering},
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

/// Runtime names are a small set; a compact insertion sort avoids pulling the
/// large generic `slice::sort_unstable_by` networks into the binary.
fn sort_small_by<T>(items: &mut [T], mut compare: impl FnMut(&T, &T) -> Ordering) {
  for i in 1..items.len() {
    let mut j = i;
    while j > 0 && compare(&items[j - 1], &items[j]) == Ordering::Greater {
      items.swap(j - 1, j);
      j -= 1;
    }
  }
}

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
  /// `id -> name`, so resolving a name during collection is a lookup instead of
  /// a scan of `names`.
  by_id: FxDashMap<RuntimeNameId, SmolStr>,
  next_id: AtomicU32,
}

impl Default for RuntimeNameInterner {
  fn default() -> Self {
    Self {
      names: FxDashMap::default(),
      by_id: FxDashMap::default(),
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
        // Publish the id before the name, so a reader that finds the name in
        // `names` can always resolve it through `by_id`.
        self.by_id.insert(id, entry.key().clone());
        entry.insert(id);
        id
      }
    }
  }

  fn get(&self, name: &str) -> Option<RuntimeNameId> {
    self.names.get(name).map(|id| *id)
  }

  fn name(&self, id: RuntimeNameId) -> SmolStr {
    self.by_id.get(&id).map_or_default(|name| name.clone())
  }

  /// Ends the collection phase: snapshots the names into an index map whose
  /// position *is* the id.
  fn freeze(&self) -> FrozenRuntimeNameInterner {
    let mut ordered = vec![SmolStr::default(); self.by_id.len()];
    for entry in self.by_id.iter() {
      if let Some(slot) = ordered.get_mut(entry.key().index()) {
        *slot = entry.value().clone();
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
  fn unfreeze(frozen: &FrozenRuntimeNameInterner) -> Self {
    let names = FxDashMap::with_capacity_and_hasher(frozen.names.len(), Default::default());
    let by_id = FxDashMap::with_capacity_and_hasher(frozen.names.len(), Default::default());
    for (index, name) in frozen.names.keys().enumerate() {
      let id = RuntimeNameId::from_index(index);
      names.insert(name.clone(), id);
      by_id.insert(id, name.clone());
    }
    Self {
      names,
      by_id,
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
      .map_or_default(|(name, _)| name.clone())
  }

  fn name_str(&self, id: RuntimeNameId) -> &str {
    self
      .names
      .get_index(id.index())
      .map_or("", |(name, _)| name.as_str())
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
/// * **Consumption**: finishing the last active collection replaces the
///   interner with a [`FrozenRuntimeNameInterner`] snapshot, so reads during
///   codegen, hashing and rendering are lock-free.
///
/// The switch goes through an atomic pointer, so a rebuild can unfreeze the
/// snapshot back into the concurrent interner while specs of the previous build
/// keep resolving their ids through the same handle. A name interned during the
/// consumption phase (a JS API or a cache restore can introduce one) publishes a
/// new snapshot that includes it.
///
/// Switching phases takes the write side of `phase_lock` and interning into the
/// collection phase takes its read side, so a freeze cannot snapshot the
/// interner while an insertion is still in flight. Reads never take the lock.
pub struct RuntimeNames {
  phase: ArcSwap<RuntimeNamePhase>,
  phase_lock: RwLock<()>,
  /// Number of compilations currently collecting names. The snapshot is only
  /// published after the last of them finishes, so a child compilation cannot
  /// freeze the names its parent is still collecting.
  collectors: AtomicUsize,
}

/// A phase transition applied through [`RuntimeNames::update_phase`].
#[derive(Clone, Copy)]
enum PhaseUpdate<'a> {
  Intern(&'a str),
  BeginCollection,
  EndCollection,
}

impl PhaseUpdate<'_> {
  // Keep the shared phase transition one non-generic function instead of
  // inlining it into every `ArcSwap::rcu` closure.
  #[inline(never)]
  fn apply(self, phase: &Arc<RuntimeNamePhase>) -> Arc<RuntimeNamePhase> {
    match (self, &**phase) {
      (PhaseUpdate::Intern(name), RuntimeNamePhase::Frozen(frozen))
        if frozen.get(name).is_none() =>
      {
        Arc::new(RuntimeNamePhase::Frozen(frozen.with_interned(name)))
      }
      (PhaseUpdate::BeginCollection, RuntimeNamePhase::Frozen(frozen)) => Arc::new(
        RuntimeNamePhase::Collecting(RuntimeNameInterner::unfreeze(frozen)),
      ),
      (PhaseUpdate::EndCollection, RuntimeNamePhase::Collecting(interner)) => {
        Arc::new(RuntimeNamePhase::Frozen(interner.freeze()))
      }
      _ => phase.clone(),
    }
  }
}

impl Default for RuntimeNames {
  fn default() -> Self {
    Self {
      phase: ArcSwap::from_pointee(RuntimeNamePhase::Collecting(RuntimeNameInterner::default())),
      phase_lock: RwLock::new(()),
      collectors: AtomicUsize::new(0),
    }
  }
}

/// Keeps a [`RuntimeNames`] in the collection phase until it is finished or
/// dropped.
#[derive(Debug)]
pub struct RuntimeNamesCollection {
  runtime_names: Arc<RuntimeNames>,
  finished: bool,
}

impl RuntimeNamesCollection {
  /// Ends this collection phase, publishing the frozen snapshot once no other
  /// compilation is still collecting names.
  pub fn finish(&mut self) {
    if std::mem::replace(&mut self.finished, true) {
      return;
    }
    self.runtime_names.end_collection();
  }
}

impl Drop for RuntimeNamesCollection {
  fn drop(&mut self) {
    self.finish();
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
      let collecting = {
        let phase = self.phase.load();
        match &**phase {
          RuntimeNamePhase::Collecting(_) => true,
          RuntimeNamePhase::Frozen(frozen) => {
            if let Some(id) = frozen.get(name) {
              return id;
            }
            false
          }
        }
      };
      if collecting {
        // Re-check under the read lock: a freeze cannot run while we insert.
        let _guard = self
          .phase_lock
          .read()
          .unwrap_or_else(PoisonError::into_inner);
        if let RuntimeNamePhase::Collecting(interner) = &**self.phase.load() {
          return interner.intern(name);
        }
        continue;
      }
      // A name interned after the freeze is missing from the snapshot; publish
      // a new snapshot that includes it.
      self.update_phase(PhaseUpdate::Intern(name));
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

  /// Starts collecting names for a compilation.
  ///
  /// The returned guard must be finished (or dropped) when the compilation is
  /// done interning names. The frozen snapshot is published only after every
  /// compilation sharing these names has finished collecting.
  pub fn begin_collection(self: Arc<Self>) -> RuntimeNamesCollection {
    {
      let _guard = self
        .phase_lock
        .write()
        .unwrap_or_else(PoisonError::into_inner);
      if self.collectors.fetch_add(1, AtomicOrdering::Relaxed) == 0 {
        self.update_phase(PhaseUpdate::BeginCollection);
      }
    }
    RuntimeNamesCollection {
      runtime_names: self,
      finished: false,
    }
  }

  /// Ends one collection phase and publishes the snapshot the consumption
  /// phase reads from once no collection is active anymore.
  fn end_collection(&self) {
    let _guard = self
      .phase_lock
      .write()
      .unwrap_or_else(PoisonError::into_inner);
    if self.collectors.fetch_sub(1, AtomicOrdering::Relaxed) != 1 {
      return;
    }
    self.update_phase(PhaseUpdate::EndCollection);
  }

  /// Applies a phase transition through a single `ArcSwap::rcu` call site so
  /// the update closure is only monomorphized once.
  fn update_phase(&self, update: PhaseUpdate<'_>) {
    self.phase.rcu(|phase| update.apply(phase));
  }

  /// The ids set in `bits`, together with their names, ordered by name.
  fn named_ids(&self, bits: &TinyBitSet) -> SmallVec<[(SmolStr, RuntimeNameId); 4]> {
    let phase = self.phase.load();
    let mut named: SmallVec<[(SmolStr, RuntimeNameId); 4]> = SmallVec::new();
    for index in bits.iter() {
      let id = RuntimeNameId::from_index(index);
      let name = match &**phase {
        RuntimeNamePhase::Collecting(interner) => interner.name(id),
        RuntimeNamePhase::Frozen(frozen) => frozen.name(id),
      };
      named.push((name, id));
    }
    if named.len() > 1 {
      sort_small_by(&mut named, |a, b| a.0.cmp(&b.0));
    }
    named
  }

  /// The ids set in `bits`, ordered by name instead of by id.
  fn sorted_ids(&self, bits: &TinyBitSet) -> SmallVec<[RuntimeNameId; 4]> {
    let mut ids: SmallVec<[RuntimeNameId; 4]> = SmallVec::new();
    for index in bits.iter() {
      ids.push(RuntimeNameId::from_index(index));
    }
    if ids.len() <= 1 {
      return ids;
    }
    match &**self.phase.load() {
      RuntimeNamePhase::Frozen(frozen) => {
        sort_small_by(&mut ids, |a, b| {
          frozen.name_str(*a).cmp(frozen.name_str(*b))
        });
        ids
      }
      RuntimeNamePhase::Collecting(_) => {
        let mut ids = SmallVec::new();
        for (_, id) in self.named_ids(bits) {
          ids.push(id);
        }
        ids
      }
    }
  }

  /// The display and identity keys of a runtime bitmap.
  fn keys_for_bits(&self, bits: &TinyBitSet) -> RuntimeSpecKeys {
    let ids = self.sorted_ids(bits);
    if ids.is_empty() {
      return RuntimeSpecKeys::default();
    }
    let phase = self.phase.load();
    match &**phase {
      RuntimeNamePhase::Frozen(frozen) => {
        Self::keys_from_names(ids.iter().map(|id| frozen.name_str(*id)))
      }
      RuntimeNamePhase::Collecting(interner) => {
        let mut names: SmallVec<[SmolStr; 4]> = SmallVec::new();
        for id in ids.iter() {
          names.push(interner.name(*id));
        }
        Self::keys_from_names(names.iter().map(|name| name.as_str()))
      }
    }
  }

  fn keys_from_names<'a>(names: impl Iterator<Item = &'a str> + Clone) -> RuntimeSpecKeys {
    let mut display = SmolStrBuilder::new();
    let mut needs_identity = false;
    for (index, name) in names.clone().enumerate() {
      if index > 0 {
        display.push('_');
      }
      if name.is_empty() || name.bytes().any(|b| b == b'_' || b == b'\\') {
        needs_identity = true;
      }
      display.push_str(name);
    }
    let display = display.finish();
    if !needs_identity {
      return RuntimeSpecKeys {
        display,
        identity: None,
      };
    }

    let mut identity = SmolStrBuilder::new();
    for (index, name) in names.enumerate() {
      if index > 0 {
        identity.push('_');
      }
      if name.is_empty() {
        // An empty name needs its own encoding so `{""}` does not collide with
        // the empty runtime set, whose key is the empty string.
        identity.push_str("\\0");
        continue;
      }
      for c in name.chars() {
        if c == '_' || c == '\\' {
          identity.push('\\');
        }
        identity.push(c);
      }
    }
    RuntimeSpecKeys {
      display,
      identity: Some(Box::new(identity.finish())),
    }
  }
}

/// The lazily built string keys of a [`RuntimeSpec`].
///
/// `identity` is only stored when it differs from the display key, i.e. when a
/// runtime name is empty or contains `_` or `\`.
#[derive(Debug, Clone, Default)]
struct RuntimeSpecKeys {
  display: RuntimeKey,
  identity: Option<Box<SmolStr>>,
}

impl RuntimeSpecKeys {
  fn identity(&self) -> &str {
    match &self.identity {
      Some(identity) => identity.as_str(),
      None => self.display.as_str(),
    }
  }
}

#[cacheable(with = Custom)]
#[derive(Debug, Clone, Default)]
#[cfg_attr(allocative, derive(rspack_allocative::Allocative))]
pub struct RuntimeSpec {
  /// The runtime names the ids in `bits` belong to. Empty specs carry none
  /// because they never need to resolve a name.
  #[cfg_attr(allocative, allocative(skip))]
  runtime_names: Option<Arc<RuntimeNames>>,
  bits: TinyBitSet,
  /// Lazily built display and identity keys. Cached together so the names are
  /// resolved and sorted at most once per spec; always kept in sync with `bits`
  /// by invalidating it on `extend`.
  #[cfg_attr(allocative, allocative(skip))]
  keys: OnceCell<RuntimeSpecKeys>,
}

impl std::fmt::Display for RuntimeSpec {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    let mut iter = self.iter();
    if let Some(first) = iter.next() {
      f.write_str(first.as_str())?;
    }
    for runtime in iter {
      f.write_str(",")?;
      f.write_str(runtime.as_str())?;
    }
    Ok(())
  }
}

impl std::hash::Hash for RuntimeSpec {
  fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
    self.bits.hash(state);
    // Specs interned by different runtime names are never equal, so mix the
    // interner identity into the hash as well.
    let interner = self
      .runtime_names
      .as_ref()
      .map_or(0usize, |runtime_names| Arc::as_ptr(runtime_names) as usize);
    std::hash::Hash::hash(&interner, state);
  }
}

impl std::cmp::PartialEq for RuntimeSpec {
  fn eq(&self, other: &Self) -> bool {
    self.bits == other.bits
      && match (&self.runtime_names, &other.runtime_names) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
      }
  }
}

impl std::cmp::Eq for RuntimeSpec {}

impl RspackHash for RuntimeSpec {
  fn hash(&self, state: &mut RspackHasher) {
    // Keep the `RuntimeSpec{key:…}` framing the derived implementation used, so
    // a runtime condition set and a boolean condition cannot hash the same
    // input (e.g. `{"true"}` vs `true`). The escaped identity key keeps the hash
    // unambiguous for names with `_` or `\`, while ordinary names hash exactly
    // like they did before (`RuntimeSpec{key:<name>}`).
    state.write(b"RuntimeSpec{key:");
    state.write(self.identity_key().as_bytes());
    state.write(b"}");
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

  /// Builds a spec from runtime names that are already interned, without
  /// interning unknown names.
  ///
  /// Unknown names are skipped: they cannot occur in any recorded runtime
  /// usage, so read-only queries that aggregate over the set observe the same
  /// result as for an unknown id. Use [`RuntimeSpec::lookup_names`] when an
  /// unknown name must make the whole lookup fail.
  pub fn from_known_names<'a>(
    runtime_names: &Arc<RuntimeNames>,
    names: impl IntoIterator<Item = &'a str>,
  ) -> Self {
    let mut bits = TinyBitSet::default();
    for name in names {
      if let Some(id) = runtime_names.get(name) {
        bits.insert(id.index());
      }
    }
    Self::from_bits(runtime_names.clone(), bits)
  }

  /// Single-name variant of [`RuntimeSpec::from_known_names`].
  pub fn from_known_name(runtime_names: &Arc<RuntimeNames>, name: &str) -> Self {
    match runtime_names.get(name) {
      Some(id) => Self::from_id(runtime_names, id),
      None => Self::default(),
    }
  }

  /// Looks up already interned runtime names without interning new ones,
  /// returning `None` when any name is unknown.
  ///
  /// Use this for lookups keyed by the exact runtime set (module hashes,
  /// code generation results); use [`RuntimeSpec::from_known_names`] for
  /// read-only usage queries that aggregate over the set.
  pub fn lookup_names<'a>(
    runtime_names: &Arc<RuntimeNames>,
    names: impl IntoIterator<Item = &'a str>,
  ) -> Option<Self> {
    let mut bits = TinyBitSet::default();
    for name in names {
      bits.insert(runtime_names.get(name)?.index());
    }
    Some(Self::from_bits(runtime_names.clone(), bits))
  }

  /// Single-name variant of [`RuntimeSpec::lookup_names`].
  pub fn lookup_name(runtime_names: &Arc<RuntimeNames>, name: &str) -> Option<Self> {
    let id = runtime_names.get(name)?;
    Some(Self::from_id(runtime_names, id))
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
      keys: OnceCell::new(),
    }
  }

  fn from_optional_names(runtime_names: Option<Arc<RuntimeNames>>, bits: TinyBitSet) -> Self {
    let runtime_names = if bits.is_empty() { None } else { runtime_names };
    Self {
      runtime_names,
      bits,
      keys: OnceCell::new(),
    }
  }

  pub fn from_runtimes<'a>(runtimes: impl IntoIterator<Item = &'a RuntimeSpec>) -> Self {
    let mut runtimes = runtimes.into_iter();
    Self::from_runtimes_iter(&mut runtimes)
  }

  fn from_runtimes_iter<'a>(runtimes: &mut dyn Iterator<Item = &'a RuntimeSpec>) -> Self {
    let mut bits = TinyBitSet::default();
    let mut runtime_names = None;
    for runtime in runtimes {
      if runtime.bits.is_empty() {
        continue;
      }
      match &runtime_names {
        None => {
          runtime_names = runtime.runtime_names.clone();
          bits.union_assign(&runtime.bits);
        }
        Some(target)
          if runtime
            .runtime_names
            .as_ref()
            .is_some_and(|other| Arc::ptr_eq(target, other)) =>
        {
          bits.union_assign(&runtime.bits);
        }
        Some(target) => {
          // The spec was interned by another compiler with its own name table:
          // re-intern its names into the target table instead of merging bit
          // positions that mean different names.
          bits.union_assign(&Self::remapped_bits(target, runtime));
        }
      }
    }
    Self::from_optional_names(runtime_names, bits)
  }

  /// The names of `other`, interned into `target`, as a bitmap in `target`'s id
  /// space.
  fn remapped_bits(target: &Arc<RuntimeNames>, other: &Self) -> TinyBitSet {
    let mut bits = TinyBitSet::default();
    for name in other.iter() {
      bits.insert(target.intern(name.as_str()).index());
    }
    bits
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
  #[inline]
  pub fn ids(&self) -> impl Iterator<Item = RuntimeNameId> + '_ {
    self.bits.iter().map(RuntimeNameId::from_index)
  }

  /// The ids of this spec, ordered by runtime name.
  pub fn sorted_ids(&self) -> impl Iterator<Item = RuntimeNameId> + use<> {
    let ids: SmallVec<[RuntimeNameId; 4]> = self
      .runtime_names
      .as_deref()
      .map_or_default(|runtime_names| runtime_names.sorted_ids(&self.bits));
    ids.into_iter()
  }

  #[inline]
  pub fn len(&self) -> usize {
    self.bits.len()
  }

  #[inline]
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

  #[inline]
  pub fn contains_id(&self, id: RuntimeNameId) -> bool {
    self.bits.contains(id.index())
  }

  /// The runtime names of this spec, ordered by name.
  pub fn iter(&self) -> impl Iterator<Item = SmolStr> + use<> {
    let mut names: SmallVec<[SmolStr; 4]> = SmallVec::new();
    if let Some(runtime_names) = self.runtime_names.as_deref() {
      for (name, _) in runtime_names.named_ids(&self.bits) {
        names.push(name);
      }
    }
    names.into_iter()
  }

  pub fn extend(&mut self, other: &Self) {
    if other.bits.is_empty() {
      return;
    }
    if self.bits.is_empty() {
      self.runtime_names = other.runtime_names.clone();
      self.bits.union_assign(&other.bits);
    } else if self.shares_name_table(other) {
      self.bits.union_assign(&other.bits);
    } else {
      let target = self
        .runtime_names
        .as_ref()
        .expect("a non-empty runtime spec has runtime names")
        .clone();
      self.bits.union_assign(&Self::remapped_bits(&target, other));
    }
    // Extending is rare compared to reading the cached keys; invalidating them
    // unconditionally avoids scanning a heap bitmap just to detect a change.
    self.keys = OnceCell::new();
  }

  pub fn union(&self, other: &Self) -> Self {
    if self.bits.is_empty() {
      return other.clone();
    }
    if other.bits.is_empty() {
      return self.clone();
    }
    let runtime_names = self
      .runtime_names
      .clone()
      .expect("a non-empty runtime spec has runtime names");
    let bits = if self.shares_name_table(other) {
      self.bits.union(&other.bits)
    } else {
      self.bits.union(&Self::remapped_bits(&runtime_names, other))
    };
    Self::from_optional_names(Some(runtime_names), bits)
  }

  /// Whether both specs resolve their ids through the same name table. Specs
  /// without a table are empty, so their bits are meaningful in any table.
  fn shares_name_table(&self, other: &Self) -> bool {
    match (&self.runtime_names, &other.runtime_names) {
      (Some(a), Some(b)) => Arc::ptr_eq(a, b),
      _ => true,
    }
  }

  pub fn intersect(&self, other: &Self) -> Self {
    if self.bits.is_empty() || other.bits.is_empty() {
      return Self::default();
    }
    let runtime_names = self
      .runtime_names
      .clone()
      .expect("a non-empty runtime spec has runtime names");
    let bits = if self.shares_name_table(other) {
      self.bits.intersect(&other.bits)
    } else {
      let mut bits = TinyBitSet::default();
      for name in self.iter() {
        if other.contains(name.as_str()) {
          let id = runtime_names
            .get(name.as_str())
            .expect("a runtime name of the spec is interned");
          bits.insert(id.index());
        }
      }
      bits
    };
    Self::from_optional_names(Some(runtime_names), bits)
  }

  pub fn difference(&self, other: &Self) -> Self {
    if self.bits.is_empty() {
      return Self::default();
    }
    if other.bits.is_empty() {
      return self.clone();
    }
    let runtime_names = self
      .runtime_names
      .clone()
      .expect("a non-empty runtime spec has runtime names");
    let bits = if self.shares_name_table(other) {
      self.bits.difference(&other.bits)
    } else {
      let mut bits = TinyBitSet::default();
      for name in self.iter() {
        if !other.contains(name.as_str()) {
          let id = runtime_names
            .get(name.as_str())
            .expect("a runtime name of the spec is interned");
          bits.insert(id.index());
        }
      }
      bits
    };
    Self::from_optional_names(Some(runtime_names), bits)
  }

  pub fn subtract(&self, other: &Self) -> Self {
    self.difference(other)
  }

  pub fn is_subset(&self, other: &Self) -> bool {
    if self.bits.is_empty() {
      return true;
    }
    if other.bits.is_empty() {
      return false;
    }
    if self.shares_name_table(other) {
      self.bits.is_subset(&other.bits)
    } else {
      self.iter().all(|name| other.contains(name.as_str()))
    }
  }

  pub fn is_superset(&self, other: &Self) -> bool {
    other.is_subset(self)
  }

  pub fn is_disjoint(&self, other: &Self) -> bool {
    if self.bits.is_empty() || other.bits.is_empty() {
      return true;
    }
    if self.shares_name_table(other) {
      self.bits.is_disjoint(&other.bits)
    } else {
      self.iter().all(|name| !other.contains(name.as_str()))
    }
  }

  pub fn as_str(&self) -> &str {
    self.keys().display.as_str()
  }

  /// An unambiguous encoding of the runtime names: sorted by name, with `\` and
  /// `_` inside a name escaped by `\` and the names joined with `_`.
  ///
  /// Unlike [`RuntimeSpec::as_str`], `{a, b}` and `{a_b}` do not collide. Names
  /// without `_` or `\` encode to the same string as `as_str`. Used wherever a
  /// string has to identify the runtime set: cache keys, runtime module
  /// identifiers and [`RspackHash`] for [`RuntimeSpec`].
  pub fn identity_key(&self) -> &str {
    self.keys().identity()
  }

  fn key(&self) -> &RuntimeKey {
    &self.keys().display
  }

  fn keys(&self) -> &RuntimeSpecKeys {
    self
      .keys
      .get_or_init(|| match self.runtime_names.as_deref() {
        Some(runtime_names) => runtime_names.keys_for_bits(&self.bits),
        None => RuntimeSpecKeys::default(),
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

/// A map keyed by a runtime set's bitmap, for keys that never leave the
/// compilation and therefore do not need a string form.
pub type RuntimeBitsMap<T> = FxHashMap<TinyBitSet, T>;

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
  filter_runtime_with(runtime, &filter)
}

/// Shared implementation of [`filter_runtime`], outlined so the closure is not
/// monomorphized into every call site.
#[inline(never)]
fn filter_runtime_with(
  runtime: Option<&RuntimeSpec>,
  filter: &dyn Fn(Option<&RuntimeSpec>) -> bool,
) -> RuntimeCondition {
  match runtime {
    None => RuntimeCondition::Boolean(filter(None)),
    Some(runtime) if runtime.len() == 1 => RuntimeCondition::Boolean(filter(Some(runtime))),
    // An empty runtime spec has no names to resolve and matches no runtime.
    Some(runtime) if runtime.is_empty() => RuntimeCondition::Boolean(false),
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

/// Compares two runtime sets by their sorted runtime names.
///
/// This is an explicit name comparator for deterministic ordering (chunk and
/// module ids), not an `Ord` implementation: it is independent of interning
/// order and, unlike the joined display key, distinguishes `{a, b}` from
/// `{a_b}`.
pub fn compare_runtime(a: &RuntimeSpec, b: &RuntimeSpec) -> Ordering {
  if a == b {
    return Ordering::Equal;
  }
  let ordering = a.as_str().cmp(b.as_str());
  if ordering != Ordering::Equal {
    return ordering;
  }
  // The display key is ambiguous when a name contains `_` or `\`; compare the
  // sorted names as a fallback so distinct sets never compare equal.
  a.iter().cmp(b.iter())
}

#[derive(Clone, Debug, Default)]
#[allow(clippy::mutable_key_type)]
pub enum RuntimeSpecMap<T> {
  #[default]
  Empty,
  SingleEntry {
    runtime: RuntimeSpec,
    value: T,
  },
  Map {
    index: FxHashMap<RuntimeSpec, u32>,
    values: Vec<T>,
  },
}

impl<T: PartialEq> PartialEq for RuntimeSpecMap<T> {
  fn eq(&self, other: &Self) -> bool {
    match (self, other) {
      (RuntimeSpecMap::Empty, RuntimeSpecMap::Empty) => true,
      (
        RuntimeSpecMap::SingleEntry {
          runtime: a_runtime,
          value: a_value,
        },
        RuntimeSpecMap::SingleEntry {
          runtime: b_runtime,
          value: b_value,
        },
      ) => a_runtime == b_runtime && a_value == b_value,
      (
        RuntimeSpecMap::Map {
          index: a_index,
          values: a_values,
        },
        RuntimeSpecMap::Map {
          index: b_index,
          values: b_values,
        },
      ) => {
        a_index.len() == b_index.len()
          && a_index.iter().all(|(runtime, a_slot)| {
            let Some(&b_slot) = b_index.get(runtime) else {
              return false;
            };
            a_values[*a_slot as usize] == b_values[b_slot as usize]
          })
      }
      _ => false,
    }
  }
}

impl<T: Eq> Eq for RuntimeSpecMap<T> {}

#[allow(clippy::mutable_key_type)]
impl<T> RuntimeSpecMap<T> {
  pub fn new() -> Self {
    Self::Empty
  }

  pub fn size(&self) -> usize {
    match self {
      RuntimeSpecMap::Empty => 0,
      RuntimeSpecMap::SingleEntry { .. } => 1,
      RuntimeSpecMap::Map { values, .. } => values.len(),
    }
  }

  pub fn get(&self, runtime: &RuntimeSpec) -> Option<&T> {
    match self {
      RuntimeSpecMap::Empty => None,
      RuntimeSpecMap::SingleEntry {
        runtime: single_runtime,
        value,
      } => {
        if is_runtime_equal(single_runtime, runtime) {
          Some(value)
        } else {
          None
        }
      }
      RuntimeSpecMap::Map { index, values } => {
        index.get(runtime).map(|&slot| &values[slot as usize])
      }
    }
  }

  pub fn get_mut(&mut self, runtime: &RuntimeSpec) -> Option<&mut T> {
    match self {
      RuntimeSpecMap::Empty => None,
      RuntimeSpecMap::SingleEntry {
        runtime: single_runtime,
        value,
      } => {
        if is_runtime_equal(single_runtime, runtime) {
          Some(value)
        } else {
          None
        }
      }
      RuntimeSpecMap::Map { index, values } => {
        index.get(runtime).map(|&slot| &mut values[slot as usize])
      }
    }
  }

  pub fn set(&mut self, runtime: RuntimeSpec, value: T) {
    if let RuntimeSpecMap::Empty = self {
      *self = RuntimeSpecMap::SingleEntry { runtime, value };
      return;
    }
    if let RuntimeSpecMap::SingleEntry {
      runtime: single_runtime,
      value: single_value,
    } = self
      && is_runtime_equal(single_runtime, &runtime)
    {
      *single_value = value;
      return;
    }

    if let RuntimeSpecMap::SingleEntry { .. } = self {
      let old = std::mem::replace(self, RuntimeSpecMap::Empty);
      let RuntimeSpecMap::SingleEntry {
        runtime: single_runtime,
        value: single_value,
      } = old
      else {
        unreachable!()
      };
      let mut index = FxHashMap::default();
      index.insert(single_runtime, 0);
      index.insert(runtime, 1);
      *self = RuntimeSpecMap::Map {
        index,
        values: vec![single_value, value],
      };
      return;
    }

    if let RuntimeSpecMap::Map { index, values } = self {
      match index.entry(runtime) {
        hash_map::Entry::Occupied(entry) => {
          values[*entry.get() as usize] = value;
        }
        hash_map::Entry::Vacant(entry) => {
          let slot = values.len() as u32;
          values.push(value);
          entry.insert(slot);
        }
      }
    }
  }

  pub fn values(&self) -> RuntimeSpecMapValues<'_, T> {
    match self {
      RuntimeSpecMap::Empty => RuntimeSpecMapValues::Empty,
      RuntimeSpecMap::SingleEntry { value, .. } => {
        RuntimeSpecMapValues::SingleEntry(std::iter::once(value))
      }
      RuntimeSpecMap::Map { values, .. } => RuntimeSpecMapValues::Map(values.iter()),
    }
  }

  pub fn iter(&self) -> RuntimeSpecMapIter<'_, T> {
    match self {
      RuntimeSpecMap::Empty => RuntimeSpecMapIter::Empty,
      RuntimeSpecMap::SingleEntry { runtime, value } => {
        RuntimeSpecMapIter::SingleEntry(Some((runtime, value)).into_iter())
      }
      RuntimeSpecMap::Map { index, values } => RuntimeSpecMapIter::Map {
        index: index.iter(),
        values,
      },
    }
  }
}

pub enum RuntimeSpecMapValues<'a, T> {
  Empty,
  SingleEntry(std::iter::Once<&'a T>),
  Map(std::slice::Iter<'a, T>),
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

pub enum RuntimeSpecMapIter<'a, T> {
  Empty,
  SingleEntry(std::option::IntoIter<(&'a RuntimeSpec, &'a T)>),
  Map {
    index: hash_map::Iter<'a, RuntimeSpec, u32>,
    values: &'a [T],
  },
}

impl<'a, T> Iterator for RuntimeSpecMapIter<'a, T> {
  type Item = (&'a RuntimeSpec, &'a T);

  fn next(&mut self) -> Option<Self::Item> {
    match self {
      RuntimeSpecMapIter::Empty => None,
      RuntimeSpecMapIter::SingleEntry(i) => i.next(),
      RuntimeSpecMapIter::Map { index, values } => index
        .next()
        .map(|(runtime, &slot)| (runtime, &values[slot as usize])),
    }
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    match self {
      RuntimeSpecMapIter::Empty => (0, Some(0)),
      RuntimeSpecMapIter::SingleEntry(i) => i.size_hint(),
      RuntimeSpecMapIter::Map { index, .. } => index.size_hint(),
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
