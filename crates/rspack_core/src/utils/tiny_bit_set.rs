use fixedbitset::FixedBitSet;

/// The number of bits that fit into [`TinyBitSet::Tiny`].
const TINY_BITS: usize = u64::BITS as usize;

/// A small bitset that stores a handful of indices inline.
///
/// Bits below 64 live in a `u64`, a single bit at index `>= 64` lives inline in
/// [`TinyBitSet::Single`], and a [`FixedBitSet`] is only allocated once at least
/// two bits are set and one of them is `>= 64`. The representation is
/// canonical:
///
/// * [`TinyBitSet::Tiny`] is used if and only if every set bit is below 64;
/// * [`TinyBitSet::Single`] is used if and only if exactly one bit is set and it
///   is `>= 64`;
/// * [`TinyBitSet::Heap`] always has a set bit at index `>= 64` and at least two
///   set bits, and its domain ends at its highest set bit.
///
/// Because of that, `Eq` and `Hash` only depend on the set contents.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TinyBitSet {
  Tiny(u64),
  Single(u32),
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
        *self = Self::from_heap(set);
      }
      Self::Single(single) if *single as usize == index => {}
      Self::Single(single) => {
        let existing = *single as usize;
        let mut set = FixedBitSet::with_capacity(index.max(existing) + 1);
        set.insert(existing);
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
      Self::Single(single) => *single as usize == index,
      Self::Heap(set) => heap_contains(set, index),
    }
  }

  /// The number of set bits.
  pub fn len(&self) -> usize {
    match self {
      Self::Tiny(bits) => bits.count_ones() as usize,
      Self::Single(_) => 1,
      Self::Heap(set) => set.count_ones(..),
    }
  }

  pub fn is_empty(&self) -> bool {
    match self {
      Self::Tiny(bits) => *bits == 0,
      Self::Single(_) => false,
      Self::Heap(set) => set.is_clear(),
    }
  }

  /// Iterates the set bits in ascending order.
  pub fn iter(&self) -> TinyBitSetIter<'_> {
    match self {
      Self::Tiny(bits) => TinyBitSetIter::Tiny(*bits),
      Self::Single(single) => TinyBitSetIter::Single(Some(*single)),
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
      (Self::Tiny(tiny), Self::Single(single)) | (Self::Single(single), Self::Tiny(tiny)) => {
        if *tiny == 0 {
          Self::Single(*single)
        } else {
          let mut set = FixedBitSet::with_capacity(*single as usize + 1);
          set.insert(*single as usize);
          Self::insert_tiny(&mut set, *tiny);
          Self::Heap(set)
        }
      }
      (Self::Single(a), Self::Single(b)) if a == b => Self::Single(*a),
      (Self::Single(a), Self::Single(b)) => {
        let mut set = FixedBitSet::with_capacity((*a).max(*b) as usize + 1);
        set.insert(*a as usize);
        set.insert(*b as usize);
        Self::Heap(set)
      }
      (Self::Single(single), Self::Heap(set)) | (Self::Heap(set), Self::Single(single)) => {
        let mut set = set.clone();
        Self::insert_bit(&mut set, *single as usize);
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
      (Self::Tiny(_), Self::Single(_)) | (Self::Single(_), Self::Tiny(_)) => Self::Tiny(0),
      (Self::Single(a), Self::Single(b)) => {
        if a == b {
          Self::Single(*a)
        } else {
          Self::Tiny(0)
        }
      }
      (Self::Single(single), Self::Heap(set)) | (Self::Heap(set), Self::Single(single)) => {
        if heap_contains(set, *single as usize) {
          Self::Single(*single)
        } else {
          Self::Tiny(0)
        }
      }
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
      // A single bit at index `>= 64` is disjoint from `Tiny`.
      (Self::Tiny(tiny), Self::Single(_)) => Self::Tiny(*tiny),
      (Self::Single(single), Self::Tiny(_)) => Self::Single(*single),
      (Self::Single(a), Self::Single(b)) => {
        if a == b {
          Self::Tiny(0)
        } else {
          Self::Single(*a)
        }
      }
      (Self::Single(single), Self::Heap(set)) => {
        if heap_contains(set, *single as usize) {
          Self::Tiny(0)
        } else {
          Self::Single(*single)
        }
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
      (Self::Heap(set), Self::Single(single)) => {
        let mut set = set.clone();
        if (*single as usize) < set.len() {
          set.set(*single as usize, false);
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
      // A single bit at index `>= 64` is never in a `Tiny` set.
      (Self::Tiny(tiny), Self::Single(_)) => *tiny == 0,
      (Self::Single(_), Self::Tiny(_)) => false,
      (Self::Single(a), Self::Single(b)) => a == b,
      (Self::Single(single), Self::Heap(set)) => heap_contains(set, *single as usize),
      // A `Heap` set has a bit that cannot be in a `Single` or `Tiny` set.
      (Self::Heap(_), Self::Tiny(_) | Self::Single(_)) => false,
      (Self::Heap(a), Self::Heap(b)) => a.is_subset(b),
    }
  }

  pub fn is_superset(&self, other: &Self) -> bool {
    other.is_subset(self)
  }

  pub fn is_disjoint(&self, other: &Self) -> bool {
    match (self, other) {
      (Self::Tiny(a), Self::Tiny(b)) => a & b == 0,
      (Self::Tiny(_), Self::Single(_)) | (Self::Single(_), Self::Tiny(_)) => true,
      (Self::Single(a), Self::Single(b)) => a != b,
      (Self::Single(single), Self::Heap(set)) | (Self::Heap(set), Self::Single(single)) => {
        !heap_contains(set, *single as usize)
      }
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

  fn insert_bit(set: &mut FixedBitSet, index: usize) {
    if index >= set.len() {
      set.grow(index + 1);
    }
    set.insert(index);
  }

  /// Restores the canonical representation after building a `FixedBitSet`.
  fn from_heap(set: FixedBitSet) -> Self {
    let Some(max) = set.maximum() else {
      return Self::Tiny(0);
    };
    if max < TINY_BITS {
      let mut bits = 0u64;
      for bit in set.ones() {
        bits |= 1u64 << bit;
      }
      return Self::Tiny(bits);
    }
    if set.count_ones(..) == 1
      && let Ok(single) = u32::try_from(max)
    {
      return Self::Single(single);
    }
    if max + 1 == set.len() {
      return Self::Heap(set);
    }
    let mut canonical = FixedBitSet::with_capacity(max + 1);
    for bit in set.ones() {
      canonical.insert(bit);
    }
    Self::Heap(canonical)
  }
}

fn heap_contains(set: &FixedBitSet, index: usize) -> bool {
  index < set.len() && set.contains(index)
}

pub enum TinyBitSetIter<'a> {
  Tiny(u64),
  Single(Option<u32>),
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
      Self::Single(single) => single.take().map(|single| single as usize),
      Self::Heap(ones) => ones.next(),
    }
  }
}
