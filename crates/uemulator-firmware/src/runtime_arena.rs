//! The bookkeeping of the heap the runtime services allocate from (`memory.rs`): a bump pointer
//! over a fixed arena, rewound at every call.

use core::alloc::Layout;

/// Room for a whole variable call: `VariableStore` copies the value it reads or writes a few
/// times, and a value is at most `MAX_VARIABLE_BYTES`.
pub const RUNTIME_ARENA_BYTES: usize = 1 << 20;

pub struct Bump {
    used: usize,
}

impl Bump {
    pub const fn new() -> Self {
        Self { used: 0 }
    }

    pub fn rewind(&mut self) {
        self.used = 0;
    }

    /// The address of `layout` in the `RUNTIME_ARENA_BYTES` at `base`, or `None` when it is full.
    pub fn allocate(&mut self, base: usize, layout: Layout) -> Option<usize> {
        let start = (base + self.used).checked_next_multiple_of(layout.align())?;
        let end = (start - base).checked_add(layout.size())?;
        if end > RUNTIME_ARENA_BYTES {
            return None;
        }
        self.used = end;
        Some(start)
    }

    /// Takes back the newest allocation; any other stays until the rewind. A walk over the
    /// variables drops each value before it reads the next, and without this the arena would
    /// have to hold all of them at once.
    pub fn release(&mut self, base: usize, address: usize, size: usize) {
        if address >= base && address - base + size == self.used {
            self.used = address - base;
        }
    }
}

/// Runs host code on an arena like the firmware's, to see whether a runtime service fits.
#[cfg(test)]
pub mod testing {
    use super::*;
    use std::alloc::{GlobalAlloc, System};
    use std::cell::{Cell, RefCell};

    #[repr(align(4096))]
    struct Arena([u8; RUNTIME_ARENA_BYTES]);

    thread_local! {
        static BASE: Cell<usize> = const { Cell::new(0) };
        static BUMP: RefCell<Bump> = const { RefCell::new(Bump::new()) };
        static OVERFLOWED: Cell<bool> = const { Cell::new(false) };
    }

    struct ArenaOrSystem;

    #[global_allocator]
    static ALLOCATOR: ArenaOrSystem = ArenaOrSystem;

    unsafe impl GlobalAlloc for ArenaOrSystem {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let base = BASE.try_with(Cell::get).unwrap_or(0);
            if base != 0 {
                match BUMP.with(|bump| bump.borrow_mut().allocate(base, layout)) {
                    Some(address) => return address as *mut u8,
                    // The firmware would panic here; a test reports it instead.
                    None => OVERFLOWED.set(true),
                }
            }
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            let base = BASE.try_with(Cell::get).unwrap_or(0);
            let address = pointer as usize;
            if base != 0 && (base..base + RUNTIME_ARENA_BYTES).contains(&address) {
                BUMP.with(|bump| bump.borrow_mut().release(base, address, layout.size()));
            } else {
                unsafe { System.dealloc(pointer, layout) }
            }
        }
    }

    /// Whether everything `call` allocates fits in the arena. Nothing it allocates may outlive
    /// it.
    pub fn fits(call: impl FnOnce()) -> bool {
        let mut arena = Box::<Arena>::new_uninit();
        OVERFLOWED.set(false);
        BUMP.with(|bump| bump.borrow_mut().rewind());
        BASE.set(arena.as_mut_ptr() as usize);
        call();
        BASE.set(0);
        !OVERFLOWED.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: usize = 0x10_0000;

    fn layout(size: usize) -> Layout {
        Layout::from_size_align(size, 16).unwrap()
    }

    #[test]
    fn the_newest_allocation_is_taken_back() {
        let mut bump = Bump::new();
        let first = bump.allocate(BASE, layout(100)).unwrap();
        let second = bump.allocate(BASE, layout(50)).unwrap();
        assert_eq!((first, second), (BASE, BASE + 112));
        bump.release(BASE, first, 100);
        assert_eq!(
            bump.allocate(BASE, layout(1)),
            Some(BASE + 176),
            "not the newest"
        );
        bump.release(BASE, BASE + 176, 1);
        assert_eq!(bump.allocate(BASE, layout(1)), Some(BASE + 176));
    }

    #[test]
    fn a_full_arena_refuses() {
        let mut bump = Bump::new();
        assert!(
            bump.allocate(BASE, layout(RUNTIME_ARENA_BYTES + 1))
                .is_none()
        );
        assert!(bump.allocate(BASE, layout(RUNTIME_ARENA_BYTES)).is_some());
        assert!(bump.allocate(BASE, layout(1)).is_none());
        bump.rewind();
        assert!(bump.allocate(BASE, layout(1)).is_some());
    }
}
