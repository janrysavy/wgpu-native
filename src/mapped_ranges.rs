use crate::native;
use parking_lot::Mutex;
use std::{cell::UnsafeCell, ptr, slice, sync::Arc};
use wgc::resource::Buffer;
use wgt::MapMode;

#[repr(align(16))]
struct AlignedBlock {
    _bytes: UnsafeCell<[u8; 16]>,
}

struct Range {
    blocks: Box<[AlignedBlock]>,
    alignment_offset: usize,
    offset: u64,
    size: usize,
    writable: bool,
}

impl Range {
    fn new(offset: u64, size: usize, alignment_offset: usize, writable: bool) -> Option<Self> {
        let count = size.checked_add(alignment_offset)?.div_ceil(16).max(1);
        let mut blocks = Vec::new();
        blocks.try_reserve_exact(count).ok()?;
        blocks.resize_with(count, || AlignedBlock {
            _bytes: UnsafeCell::new([0; 16]),
        });
        Some(Self {
            blocks: blocks.into_boxed_slice(),
            alignment_offset,
            offset,
            size,
            writable,
        })
    }

    fn pointer(&self) -> *mut u8 {
        // The aligned blocks are contiguous with no padding between their
        // sixteen-byte arrays. UnsafeCell permits writes by the C caller.
        unsafe {
            self.blocks
                .as_ptr()
                .cast::<u8>()
                .cast_mut()
                .add(self.alignment_offset)
        }
    }

    fn overlaps(&self, offset: u64, end: u64) -> bool {
        offset < self.offset + self.size as u64 && self.offset < end
    }
}

#[derive(Default)]
struct State {
    ranges: Vec<Range>,
    // Standard MAP_WRITE buffers may only also have COPY_SRC. The CPU
    // is their only producer. Keep prior bytes without reading GPU write-only
    // memory. Never expose this growable allocation to C.
    written: Vec<u8>,
    mapped_at: Option<usize>,
    epoch: u64,
    pending: usize,
    destroyed: bool,
    deferred: Option<Vec<Box<dyn FnOnce() + Send>>>,
}

pub(crate) struct MappedRanges {
    state: Mutex<State>,
    device: std::sync::Weak<wgc::device::Device>,
    operation: Mutex<()>,
}

impl MappedRanges {
    pub(crate) fn new(mapped: bool, device: &Arc<wgc::device::Device>) -> Self {
        Self {
            state: Mutex::new(State {
                mapped_at: mapped.then_some(0),
                ..Default::default()
            }),
            device: Arc::downgrade(device),
            operation: Mutex::new(()),
        }
    }

    pub(crate) fn status(&self) -> native::WGPUBufferMapState {
        let state = self.state.lock();
        if !self.device.upgrade().is_some_and(|d| d.is_valid()) {
            return native::WGPUBufferMapState_Unmapped;
        }
        if state.mapped_at.is_some() {
            native::WGPUBufferMapState_Mapped
        } else if state.pending != 0 && !state.destroyed {
            native::WGPUBufferMapState_Pending
        } else {
            native::WGPUBufferMapState_Unmapped
        }
    }

    // Serialize registration and cancellation in wrapper and core. The core
    // can deliver a completion inline. Drain only after releasing both locks
    // so two cancellation callbacks can safely operate on each other's buffers.
    pub(crate) fn operate(&self, action: impl FnOnce()) {
        let callbacks = {
            let _operation = self.operation.lock();
            self.state.lock().deferred = Some(Vec::new());
            action();
            self.state.lock().deferred.take().unwrap()
        };
        for callback in callbacks {
            callback();
        }
    }

    pub(crate) fn dispatch(&self, callback: impl FnOnce() + Send + 'static) {
        {
            let mut state = self.state.lock();
            if let Some(deferred) = &mut state.deferred {
                deferred.push(Box::new(callback));
                return;
            }
        }
        callback();
    }

    pub(crate) fn begin_map(&self) -> (u64, bool) {
        let mut state = self.state.lock();
        state.pending += 1;
        (
            state.epoch,
            self.device.upgrade().is_some_and(|d| d.is_valid()),
        )
    }

    // Poll may collect multiple successes before the first callback cancels
    // a later one. Never let a stale completion resurrect an old mapping.
    pub(crate) fn complete_map(
        &self,
        (epoch, was_valid): (u64, bool),
        offset: usize,
        success: bool,
    ) -> bool {
        let mut state = self.state.lock();
        if state.epoch != epoch {
            return false;
        }
        state.pending -= 1;
        if (success || was_valid)
            && (state.destroyed || !self.device.upgrade().is_some_and(|d| d.is_valid()))
        {
            return false;
        }
        if success {
            state.mapped_at = Some(offset);
        }
        true
    }

    pub(crate) fn get(
        &self,
        buffer: &Arc<Buffer>,
        offset: usize,
        size: Option<usize>,
        writable: bool,
    ) -> *mut u8 {
        self.access(buffer, offset, size, writable, None)
            .unwrap_or_else(|| {
                log::warn!("Invalid or unavailable mapped buffer range");
                ptr::null_mut()
            })
    }

    // SAFETY: data must be valid for size bytes in the selected direction.
    pub(crate) unsafe fn copy(
        &self,
        buffer: &Arc<Buffer>,
        offset: usize,
        data: *mut u8,
        size: usize,
        write: bool,
    ) -> bool {
        self.access(buffer, offset, Some(size), write, Some(data))
            .is_some()
    }

    fn access(
        &self,
        buffer: &Arc<Buffer>,
        offset: usize,
        requested_size: Option<usize>,
        writable: bool,
        copy: Option<*mut u8>,
    ) -> Option<*mut u8> {
        let mut state = self.state.lock();
        let base = state.mapped_at?;
        if !self.device.upgrade()?.is_valid() {
            return None;
        }
        let mapping = buffer
            .get_mapped_range(offset as u64, requested_size.map(|size| size as u64))
            .ok()?;
        if writable && mapping.mode() != MapMode::Write {
            return None;
        }
        let size = usize::try_from(mapping.len()).ok()?;
        let end = offset.checked_add(size)?;
        if state
            .ranges
            .iter()
            .any(|r| (writable || r.writable) && r.overlaps(offset as u64, end as u64))
        {
            return None;
        }

        // Guard lifetimes end before returning to C. A direct copy has no
        // outstanding pointer and needs no persistent range reservation.
        let mirror = mapping.mode() == MapMode::Write
            && (buffer.usage().contains(wgt::BufferUsages::MAP_WRITE)
                || copy.is_some() && writable
                || !state.written.is_empty());
        if mirror && size != 0 && end > state.written.len() {
            let extra = end - state.written.len();
            state.written.try_reserve(extra).ok()?;
            state.written.resize(end, 0);
        }
        if let Some(data) = copy {
            if writable {
                // SAFETY: validated non-null C source, separate from core and mirror.
                let bytes = unsafe { slice::from_raw_parts(data, size) };
                mapping.write_slice().copy_from_slice(bytes);
                if mirror && size != 0 {
                    state.written[offset..end].copy_from_slice(bytes);
                }
            } else if size != 0 {
                // SAFETY: validated non-null C destination with room for size bytes.
                unsafe {
                    if mapping.mode() == MapMode::Read {
                        ptr::copy_nonoverlapping(mapping.read_slice().as_ptr(), data, size);
                    } else if mirror {
                        ptr::copy_nonoverlapping(state.written[offset..].as_ptr(), data, size);
                    } else {
                        ptr::write_bytes(data, 0, size);
                    }
                }
            }
            return Some(data);
        }
        state.ranges.try_reserve(1).ok()?;
        let range = Range::new(
            offset as u64,
            size,
            base.wrapping_add(offset) % 16,
            writable,
        )?;
        let pointer = range.pointer();
        // SAFETY: new range is unique and independent of both source allocations.
        unsafe {
            if mapping.mode() == MapMode::Read {
                ptr::copy_nonoverlapping(mapping.read_slice().as_ptr(), pointer, size);
            } else if mirror && size != 0 {
                ptr::copy_nonoverlapping(state.written[offset..].as_ptr(), pointer, size);
            }
        }
        state.ranges.push(range);
        Some(pointer)
    }

    pub(crate) fn unmap(&self, buffer: &Arc<Buffer>) {
        self.operate(|| {
            {
                let mut state = self.state.lock();
                state.mapped_at = None;
                state.epoch = state.epoch.wrapping_add(1);
                state.pending = 0;
                if !buffer.usage().contains(wgt::BufferUsages::MAP_WRITE) {
                    state.written = Vec::new();
                }
                let ranges = std::mem::take(&mut state.ranges);
                for range in ranges
                    .iter()
                    .filter(|range| range.writable && range.size != 0)
                {
                    // C callers must stop accessing ranges before unmapping.
                    let data = unsafe { slice::from_raw_parts(range.pointer(), range.size) };
                    let start = range.offset as usize;
                    if buffer.usage().contains(wgt::BufferUsages::MAP_WRITE) {
                        state.written[start..start + range.size].copy_from_slice(data);
                    }
                    match buffer.get_mapped_range(range.offset, Some(range.size as u64)) {
                        Ok(mapping) => mapping.write_slice().copy_from_slice(data),
                        Err(error) => {
                            log::warn!("Could not write back a mapped buffer range: {error}")
                        }
                    }
                }
            }
            // Cancellation can synchronously re-enter the API or release the handle.
            buffer.unmap();
        });
    }

    pub(crate) fn destroy(&self, buffer: &Arc<Buffer>) {
        self.operate(|| {
            {
                let mut state = self.state.lock();
                state.destroyed = true;
                state.mapped_at = None;
                state.epoch = state.epoch.wrapping_add(1);
                state.pending = 0;
                state.ranges.clear();
                state.written = Vec::new();
            }
            buffer.destroy();
        });
    }
}
