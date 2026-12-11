//! The process's physical footprint: the number `footprint` and `vmmap` print, and what a context's allocations
//! cost the moment llama.cpp makes them (no llama.cpp API reports a KV cache's size). Only macOS answers; elsewhere
//! nothing is known and nothing is billed for a context.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;

/// The footprint in bytes, or null where the kernel does not answer.
pub fn bytes() ?u64 {
    if (builtin.os.tag != .macos) return null;
    var info: std.c.task_vm_info_data_t = std.mem.zeroes(std.c.task_vm_info_data_t);
    var count: std.c.mach_msg_type_number_t = std.c.TASK.VM.INFO_COUNT;
    if (std.c.task_info(std.c.mach_task_self(), std.c.TASK.VM.INFO, @ptrCast(&info), &count) != 0) return null;
    return info.phys_footprint;
}

/// What a block allocated while nothing else ran: the footprint after it less the one before, never below zero
/// (another thread may have freed memory meanwhile; the block's own cost is still what it is).
pub fn delta(before: ?u64, after: ?u64) u64 {
    const b = before orelse return 0;
    const a = after orelse return 0;
    return a -| b;
}

test "footprint: a macOS process reads one; another platform reads none" {
    const got = bytes();
    if (builtin.os.tag == .macos) {
        const n = got.?;
        try testing.expect(n > 0);
        try testing.expect(n < 1 << 48);
    } else {
        try testing.expect(got == null);
    }
    try testing.expectEqual(@as(u64, 0), delta(null, got));
    try testing.expectEqual(@as(u64, 0), delta(@as(u64, 10), @as(u64, 4)));
    try testing.expectEqual(@as(u64, 6), delta(@as(u64, 10), @as(u64, 16)));
}
