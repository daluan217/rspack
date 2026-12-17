use fixedbitset::FixedBitSet;

/// The number of bits that fit into the inline `u64` representation.
const TINY_BITS: usize = u64::BITS as usize;

/// A small bitset that stores a handful of indices inline.
///
/// Bits below 64 live in a `u64`, a single bit at index `>= 64` lives inline in
/// the single-bit representation, and a [`FixedBitSet`] is only allocated once
/// at least two bits are set and one of them is `>= 64`. The representation is
/// canonical:
///
/// * the inline `u64` is used if and only if every set bit is below 64;
/// * the single-bit representation is used if and only if exactly one bit is
///   set and it is `>= 64`;
/// * the heap representation always has a set bit at index `>= 64` and at least
///   two set bits, and its domain ends at its highest set bit.
///
/// The representation is private so callers cannot construct non-canonical
/// values, which `Eq` and `Hash` rely on.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TinyBitSet(TinyBitSetRepr);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TinyBitSetRepr {
  Tiny(u64),
  Single(u32),
  Heap(FixedBitSet),
}

impl Default for TinyBitSet {
  fn default() -> Self {
    Self(TinyBitSetRepr::Tiny(0))
  }
}

#[cfg(allocative)]
impl rspack_allocative::Allocative for TinyBitSet {
  fn visit<'a, 'b: 'a>(&self, visitor: &'a mut rspack_allocative::Visitor<'b>) {
    let mut visitor = visitor.enter_self_sized::<Self>();
    if let TinyBitSetRepr::Heap(set) = &self.0 {
      // Visit the bitset through its `Allocative` adapter so its buffer is
      // recorded as a separate heap allocation instead of inline bytes.
      visitor.visit_field(rspack_allocative::Key::new("heap"), set);
    }
    visitor.exit();
  }
}

impl TinyBitSet {
  pub fn insert(&mut self, index: usize) {
    match &mut self.0 {
      TinyBitSetRepr::Tiny(bits) if index < TINY_BITS => *bits |= 1u64 << index,
      TinyBitSetRepr::Tiny(bits) if *bits == 0 && u32::try_from(index).is_ok() => {
        // A single bit at index `>= 64` lives inline in `Single`, so skip
        // building and discarding a heap bitset for it.
        self.0 = TinyBitSetRepr::Single(index as u32);
      }
      TinyBitSetRepr::Tiny(bits) => {
        let mut set = FixedBitSet::with_capacity(index + 1);
        let mut rest = *bits;
        while rest != 0 {
          let bit = rest.trailing_zeros() as usize;
          set.insert(bit);
          rest &= rest - 1;
        }
        set.insert(index);
        self.0 = Self::from_heap(set).0;
      }
      TinyBitSetRepr::Single(single) if *single as usize == index => {}
      TinyBitSetRepr::Single(single) => {
        let existing = *single as usize;
        let mut set = FixedBitSet::with_capacity(index.max(existing) + 1);
        set.insert(existing);
        set.insert(index);
        self.0 = TinyBitSetRepr::Heap(set);
      }
      TinyBitSetRepr::Heap(set) => {
        if index >= set.len() {
          set.grow(index + 1);
        }
        set.insert(index);
      }
    }
  }

  #[inline]
  pub fn contains(&self, index: usize) -> bool {
    match &self.0 {
      TinyBitSetRepr::Tiny(bits) => index < TINY_BITS && (bits >> index) & 1 == 1,
      TinyBitSetRepr::Single(single) => *single as usize == index,
      TinyBitSetRepr::Heap(set) => heap_contains(set, index),
    }
  }

  /// The number of set bits.
  #[inline]
  pub fn len(&self) -> usize {
    match &self.0 {
      TinyBitSetRepr::Tiny(bits) => bits.count_ones() as usize,
      TinyBitSetRepr::Single(_) => 1,
      TinyBitSetRepr::Heap(set) => set.count_ones(..),
    }
  }

  #[inline]
  pub fn is_empty(&self) -> bool {
    match &self.0 {
      TinyBitSetRepr::Tiny(bits) => *bits == 0,
      TinyBitSetRepr::Single(_) => false,
      TinyBitSetRepr::Heap(set) => set.is_clear(),
    }
  }

  /// Iterates the set bits in ascending order.
  #[inline]
  pub fn iter(&self) -> TinyBitSetIter<'_> {
    match &self.0 {
      TinyBitSetRepr::Tiny(bits) => TinyBitSetIter {
        bits: *bits,
        base: 0,
        blocks: [].iter(),
      },
      TinyBitSetRepr::Single(single) => TinyBitSetIter {
        bits: 1,
        base: *single as usize,
        blocks: [].iter(),
      },
      TinyBitSetRepr::Heap(set) => TinyBitSetIter {
        bits: 0,
        base: 0usize.wrapping_sub(usize::BITS as usize),
        blocks: set.as_slice().iter(),
      },
    }
  }

  pub fn union(&self, other: &Self) -> Self {
    let mut result = self.clone();
    result.union_assign(other);
    result
  }

  /// Adds every bit of `other` to `self` in place.
  ///
  /// Unlike `union`, this does not clone a heap bitset of `self`, so repeated
  /// unions into the same set stay linear.
  pub fn union_assign(&mut self, other: &Self) {
    match &mut self.0 {
      TinyBitSetRepr::Heap(set) => {
        match &other.0 {
          TinyBitSetRepr::Tiny(bits) => Self::insert_tiny(set, *bits),
          TinyBitSetRepr::Single(single) => Self::insert_bit(set, *single as usize),
          TinyBitSetRepr::Heap(other_set) => {
            if other_set.len() > set.len() {
              set.grow(other_set.len());
            }
            set.union_with(other_set);
          }
        }
        return;
      }
      TinyBitSetRepr::Tiny(bits) => {
        if let TinyBitSetRepr::Tiny(other_bits) = &other.0 {
          *bits |= *other_bits;
          return;
        }
      }
      TinyBitSetRepr::Single(single) => {
        if let TinyBitSetRepr::Single(other_single) = &other.0 {
          if single != other_single {
            let mut set = FixedBitSet::with_capacity((*single).max(*other_single) as usize + 1);
            set.insert(*single as usize);
            set.insert(*other_single as usize);
            self.0 = TinyBitSetRepr::Heap(set);
          }
          return;
        }
      }
    }
    // `self` is inline `u64` or `Single` here and `other` is neither inline
    // `u64` for an inline `u64` self nor `Single` for a `Single` self.
    let next = match (&self.0, &other.0) {
      (TinyBitSetRepr::Tiny(tiny), TinyBitSetRepr::Single(single)) if *tiny == 0 => {
        TinyBitSetRepr::Single(*single)
      }
      (TinyBitSetRepr::Tiny(tiny), TinyBitSetRepr::Single(single)) => {
        let mut set = FixedBitSet::with_capacity(*single as usize + 1);
        set.insert(*single as usize);
        Self::insert_tiny(&mut set, *tiny);
        TinyBitSetRepr::Heap(set)
      }
      (TinyBitSetRepr::Tiny(tiny), TinyBitSetRepr::Heap(set)) => {
        let mut set = set.clone();
        Self::insert_tiny(&mut set, *tiny);
        TinyBitSetRepr::Heap(set)
      }
      (TinyBitSetRepr::Single(single), TinyBitSetRepr::Tiny(tiny)) => {
        if *tiny == 0 {
          TinyBitSetRepr::Single(*single)
        } else {
          let mut set = FixedBitSet::with_capacity(*single as usize + 1);
          set.insert(*single as usize);
          Self::insert_tiny(&mut set, *tiny);
          TinyBitSetRepr::Heap(set)
        }
      }
      (TinyBitSetRepr::Single(single), TinyBitSetRepr::Heap(set)) => {
        let mut set = set.clone();
        Self::insert_bit(&mut set, *single as usize);
        TinyBitSetRepr::Heap(set)
      }
      _ => unreachable!("handled above"),
    };
    self.0 = next;
  }

  pub fn intersect(&self, other: &Self) -> Self {
    use TinyBitSetRepr::{Heap, Single, Tiny};
    let repr = match (&self.0, &other.0) {
      (Tiny(a), Tiny(b)) => Tiny(a & b),
      (Tiny(_), Single(_)) | (Single(_), Tiny(_)) => Tiny(0),
      (Single(a), Single(b)) => {
        if a == b {
          Single(*a)
        } else {
          Tiny(0)
        }
      }
      (Single(single), Heap(set)) | (Heap(set), Single(single)) => {
        if heap_contains(set, *single as usize) {
          Single(*single)
        } else {
          Tiny(0)
        }
      }
      (Tiny(tiny), Heap(set)) | (Heap(set), Tiny(tiny)) => {
        let mut bits = 0u64;
        for bit in set.ones() {
          if bit >= TINY_BITS {
            break;
          }
          if (tiny >> bit) & 1 == 1 {
            bits |= 1u64 << bit;
          }
        }
        Tiny(bits)
      }
      (Heap(a), Heap(b)) => {
        let mut set = a.clone();
        set.intersect_with(b);
        return Self::from_heap(set);
      }
    };
    Self(repr)
  }

  pub fn difference(&self, other: &Self) -> Self {
    use TinyBitSetRepr::{Heap, Single, Tiny};
    let repr = match (&self.0, &other.0) {
      (Tiny(a), Tiny(b)) => Tiny(a & !b),
      (Tiny(tiny), Heap(set)) => {
        let mut bits = *tiny;
        for bit in set.ones() {
          if bit >= TINY_BITS {
            break;
          }
          bits &= !(1u64 << bit);
        }
        Tiny(bits)
      }
      // A single bit at index `>= 64` is disjoint from `Tiny`.
      (Tiny(tiny), Single(_)) => Tiny(*tiny),
      (Single(single), Tiny(_)) => Single(*single),
      (Single(a), Single(b)) => {
        if a == b {
          Tiny(0)
        } else {
          Single(*a)
        }
      }
      (Single(single), Heap(set)) => {
        if heap_contains(set, *single as usize) {
          Tiny(0)
        } else {
          Single(*single)
        }
      }
      (Heap(set), Tiny(tiny)) => {
        let mut set = set.clone();
        let mut rest = *tiny;
        while rest != 0 {
          let bit = rest.trailing_zeros() as usize;
          if bit < set.len() {
            set.set(bit, false);
          }
          rest &= rest - 1;
        }
        return Self::from_heap(set);
      }
      (Heap(set), Single(single)) => {
        let mut set = set.clone();
        if (*single as usize) < set.len() {
          set.set(*single as usize, false);
        }
        return Self::from_heap(set);
      }
      (Heap(a), Heap(b)) => {
        let mut set = a.clone();
        set.difference_with(b);
        return Self::from_heap(set);
      }
    };
    Self(repr)
  }

  pub fn is_subset(&self, other: &Self) -> bool {
    use TinyBitSetRepr::{Heap, Single, Tiny};
    match (&self.0, &other.0) {
      (Tiny(a), Tiny(b)) => a & !b == 0,
      (Tiny(tiny), Heap(set)) => {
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
      (Tiny(tiny), Single(_)) => *tiny == 0,
      (Single(_), Tiny(_)) => false,
      (Single(a), Single(b)) => a == b,
      (Single(single), Heap(set)) => heap_contains(set, *single as usize),
      // A `Heap` set has a bit that cannot be in a `Single` or `Tiny` set.
      (Heap(_), Tiny(_) | Single(_)) => false,
      (Heap(a), Heap(b)) => a.is_subset(b),
    }
  }

  pub fn is_superset(&self, other: &Self) -> bool {
    other.is_subset(self)
  }

  pub fn is_disjoint(&self, other: &Self) -> bool {
    use TinyBitSetRepr::{Heap, Single, Tiny};
    match (&self.0, &other.0) {
      (Tiny(a), Tiny(b)) => a & b == 0,
      (Tiny(_), Single(_)) | (Single(_), Tiny(_)) => true,
      (Single(a), Single(b)) => a != b,
      (Single(single), Heap(set)) | (Heap(set), Single(single)) => {
        !heap_contains(set, *single as usize)
      }
      (Tiny(tiny), Heap(set)) | (Heap(set), Tiny(tiny)) => set
        .ones()
        .take_while(|bit| *bit < TINY_BITS)
        .all(|bit| (tiny >> bit) & 1 == 0),
      (Heap(a), Heap(b)) => a.is_disjoint(b),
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
      return Self(TinyBitSetRepr::Tiny(0));
    };
    if max < TINY_BITS {
      let mut bits = 0u64;
      for bit in set.ones() {
        bits |= 1u64 << bit;
      }
      return Self(TinyBitSetRepr::Tiny(bits));
    }
    if set.count_ones(..) == 1
      && let Ok(single) = u32::try_from(max)
    {
      return Self(TinyBitSetRepr::Single(single));
    }
    if max + 1 == set.len() {
      return Self(TinyBitSetRepr::Heap(set));
    }
    let mut canonical = FixedBitSet::with_capacity(max + 1);
    for bit in set.ones() {
      canonical.insert(bit);
    }
    Self(TinyBitSetRepr::Heap(canonical))
  }
}

fn heap_contains(set: &FixedBitSet, index: usize) -> bool {
  index < set.len() && set.contains(index)
}

pub struct TinyBitSetIter<'a> {
  /// The remaining bits of the current word. A single bit outside the inline
  /// `u64` range is stored as `1` with its index in `base`.
  bits: u64,
  /// The index of bit 0 in `bits`.
  base: usize,
  /// Heap words for the multi-word representation.
  blocks: core::slice::Iter<'a, usize>,
}

impl Iterator for TinyBitSetIter<'_> {
  type Item = usize;

  #[inline]
  fn next(&mut self) -> Option<Self::Item> {
    loop {
      if self.bits != 0 {
        let bit = self.bits.trailing_zeros() as usize;
        self.bits &= self.bits - 1;
        return Some(self.base + bit);
      }
      let &block = self.blocks.next()?;
      self.base = self.base.wrapping_add(usize::BITS as usize);
      if block != 0 {
        self.bits = block as u64;
      }
    }
  }
}
