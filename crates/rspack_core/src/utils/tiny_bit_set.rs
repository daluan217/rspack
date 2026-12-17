use fixedbitset::FixedBitSet;

/// The number of bits that fit into [`TinyBitSet::Tiny`].
const TINY_BITS: usize = u64::BITS as usize;

/// A small bitset that stores a handful of indices inline.
///
/// Bits below 64 live in a `u64`; a [`FixedBitSet`] is only allocated once a
/// bit at index `>= 64` is inserted. The representation is canonical:
///
/// * [`TinyBitSet::Tiny`] is used if and only if every set bit is below 64;
/// * [`TinyBitSet::Heap`] always has a set bit at index `>= 64` and its domain
///   ends at its highest set bit.
///
/// Because of that, `Eq` and `Hash` only depend on the set contents.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TinyBitSet {
  Tiny(u64),
  Heap(FixedBitSet),
}

impl Default for TinyBitSet {
  fn default() -> Self {
    Self::Tiny(0)
  }
}

#[cfg(allocative)]
impl rspack_allocative::Allocative for TinyBitSet {
  fn visit<'a, 'b: 'a>(&self, visitor: &'a mut rspack_allocative::Visitor<'b>) {
    let mut visitor = visitor.enter_self_sized::<Self>();
    if let Self::Heap(set) = self {
      visitor.visit_simple(
        rspack_allocative::Key::new("heap"),
        set.as_slice().len() * std::mem::size_of::<fixedbitset::Block>(),
      );
    }
    visitor.exit();
  }
}

impl TinyBitSet {
  pub fn insert(&mut self, index: usize) {
    match self {
      Self::Tiny(bits) if index < TINY_BITS => *bits |= 1u64 << index,
      Self::Tiny(bits) => {
        let mut set = FixedBitSet::with_capacity(index + 1);
        let mut rest = *bits;
        while rest != 0 {
          let bit = rest.trailing_zeros() as usize;
          set.insert(bit);
          rest &= rest - 1;
        }
        set.insert(index);
        *self = Self::Heap(set);
      }
      Self::Heap(set) => {
        if index >= set.len() {
          set.grow(index + 1);
        }
        set.insert(index);
      }
    }
  }

  pub fn contains(&self, index: usize) -> bool {
    match self {
      Self::Tiny(bits) => index < TINY_BITS && (bits >> index) & 1 == 1,
      Self::Heap(set) => index < set.len() && set.contains(index),
    }
  }

  /// The number of set bits.
  pub fn len(&self) -> usize {
    match self {
      Self::Tiny(bits) => bits.count_ones() as usize,
      Self::Heap(set) => set.count_ones(..),
    }
  }

  pub fn is_empty(&self) -> bool {
    match self {
      Self::Tiny(bits) => *bits == 0,
      Self::Heap(set) => set.is_clear(),
    }
  }

  /// Iterates the set bits in ascending order.
  pub fn iter(&self) -> TinyBitSetIter<'_> {
    match self {
      Self::Tiny(bits) => TinyBitSetIter::Tiny(*bits),
      Self::Heap(set) => TinyBitSetIter::Heap(set.ones()),
    }
  }

  pub fn union(&self, other: &Self) -> Self {
    match (self, other) {
      (Self::Tiny(a), Self::Tiny(b)) => Self::Tiny(a | b),
      (Self::Tiny(tiny), Self::Heap(set)) | (Self::Heap(set), Self::Tiny(tiny)) => {
        let mut set = set.clone();
        Self::insert_tiny(&mut set, *tiny);
        Self::Heap(set)
      }
      (Self::Heap(a), Self::Heap(b)) => {
        let mut set = a.clone();
        set.union_with(b);
        Self::Heap(set)
      }
    }
  }

  pub fn intersect(&self, other: &Self) -> Self {
    match (self, other) {
      (Self::Tiny(a), Self::Tiny(b)) => Self::Tiny(a & b),
      (Self::Tiny(tiny), Self::Heap(set)) | (Self::Heap(set), Self::Tiny(tiny)) => {
        let mut bits = 0u64;
        for bit in set.ones() {
          if bit >= TINY_BITS {
            break;
          }
          if (tiny >> bit) & 1 == 1 {
            bits |= 1u64 << bit;
          }
        }
        Self::Tiny(bits)
      }
      (Self::Heap(a), Self::Heap(b)) => {
        let mut set = a.clone();
        set.intersect_with(b);
        Self::from_heap(set)
      }
    }
  }

  pub fn difference(&self, other: &Self) -> Self {
    match (self, other) {
      (Self::Tiny(a), Self::Tiny(b)) => Self::Tiny(a & !b),
      (Self::Tiny(tiny), Self::Heap(set)) => {
        let mut bits = *tiny;
        for bit in set.ones() {
          if bit >= TINY_BITS {
            break;
          }
          bits &= !(1u64 << bit);
        }
        Self::Tiny(bits)
      }
      (Self::Heap(set), Self::Tiny(tiny)) => {
        let mut set = set.clone();
        let mut rest = *tiny;
        while rest != 0 {
          let bit = rest.trailing_zeros() as usize;
          if bit < set.len() {
            set.set(bit, false);
          }
          rest &= rest - 1;
        }
        Self::from_heap(set)
      }
      (Self::Heap(a), Self::Heap(b)) => {
        let mut set = a.clone();
        set.difference_with(b);
        Self::from_heap(set)
      }
    }
  }

  pub fn is_subset(&self, other: &Self) -> bool {
    match (self, other) {
      (Self::Tiny(a), Self::Tiny(b)) => a & !b == 0,
      (Self::Tiny(tiny), Self::Heap(set)) => {
        let mut bits = *tiny;
        for bit in set.ones() {
          if bit >= TINY_BITS {
            break;
          }
          bits &= !(1u64 << bit);
        }
        bits == 0
      }
      // A `Heap` set always contains a bit that cannot be in a `Tiny` set.
      (Self::Heap(_), Self::Tiny(_)) => false,
      (Self::Heap(a), Self::Heap(b)) => a.is_subset(b),
    }
  }

  pub fn is_superset(&self, other: &Self) -> bool {
    other.is_subset(self)
  }

  pub fn is_disjoint(&self, other: &Self) -> bool {
    match (self, other) {
      (Self::Tiny(a), Self::Tiny(b)) => a & b == 0,
      (Self::Tiny(tiny), Self::Heap(set)) | (Self::Heap(set), Self::Tiny(tiny)) => set
        .ones()
        .take_while(|bit| *bit < TINY_BITS)
        .all(|bit| (tiny >> bit) & 1 == 0),
      (Self::Heap(a), Self::Heap(b)) => a.is_disjoint(b),
    }
  }

  fn insert_tiny(set: &mut FixedBitSet, tiny: u64) {
    let mut rest = tiny;
    while rest != 0 {
      let bit = rest.trailing_zeros() as usize;
      set.insert(bit);
      rest &= rest - 1;
    }
  }

  /// Restores the canonical representation after mutating a `FixedBitSet`.
  fn from_heap(set: FixedBitSet) -> Self {
    match set.maximum() {
      None => Self::Tiny(0),
      Some(max) if max < TINY_BITS => {
        let mut bits = 0u64;
        for bit in set.ones() {
          bits |= 1u64 << bit;
        }
        Self::Tiny(bits)
      }
      Some(max) if max + 1 == set.len() => Self::Heap(set),
      Some(max) => {
        let mut canonical = FixedBitSet::with_capacity(max + 1);
        for bit in set.ones() {
          canonical.insert(bit);
        }
        Self::Heap(canonical)
      }
    }
  }
}

pub enum TinyBitSetIter<'a> {
  Tiny(u64),
  Heap(fixedbitset::Ones<'a>),
}

impl Iterator for TinyBitSetIter<'_> {
  type Item = usize;

  fn next(&mut self) -> Option<Self::Item> {
    match self {
      Self::Tiny(bits) => {
        if *bits == 0 {
          return None;
        }
        let bit = bits.trailing_zeros() as usize;
        *bits &= *bits - 1;
        Some(bit)
      }
      Self::Heap(ones) => ones.next(),
    }
  }
}
