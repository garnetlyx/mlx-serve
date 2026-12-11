//! Opening a llama.cpp engine and its context from the settings that shape a load: sequences, KV quant, prefill
//! batch and MTP drafts.

const std = @import("std");
const model_discovery = @import("../../host/registry/discovery.zig");
const log = @import("../../sdk/util/log.zig");
const ffi = @import("ffi.zig");
const gguf_files = @import("../../sdk/quant/gguf/files.zig");

/// Sequences one context holds at most.
pub const max_seqs = 64;

pub const Settings = @import("../../sdk/quant/gguf/llama_settings.zig").Settings;
pub const LlamaKvQuant = @import("../../sdk/quant/gguf/llama_settings.zig").LlamaKvQuant;

pub fn Opened(comptime bridge: type) type {
    return struct { engine: *bridge.LlamaEngine, ctx: *bridge.LlamaContext };
}

/// Opens the GGUF at `path` on `bridge` (`bridge.zig`, or a test double) with a context of `s.seqs` sequences of
/// `ctx_size` tokens each.
pub fn open(comptime bridge: type, io: std.Io, gpa: std.mem.Allocator, path: []const u8, s: Settings, ctx_size: u32) !Opened(bridge) {
    const engine = try openEngine(bridge, io, gpa, path, s);
    errdefer engine.close();
    const ctx = try openContext(bridge, engine, s, ctx_size);
    return .{ .engine = engine, .ctx = ctx };
}

/// The loaded GGUF with its sidecars. Kept across the context attempts of one open: a window that does not
/// allocate is retried smaller on the same weights.
pub fn openEngine(comptime bridge: type, io: std.Io, gpa: std.mem.Allocator, path: []const u8, s: Settings) !*bridge.LlamaEngine {
    log.info("[llama] opening engine: {s}\n", .{path});
    const mtp_path: ?[]u8 = if (s.mtp_drafts > 0) model_discovery.findLlamaMtpSidecar(io, gpa, path) else null;
    defer if (mtp_path) |p| gpa.free(p);
    if (mtp_path) |p| log.info("[llama] MTP draft head: {s}\n", .{p});
    const engine = try bridge.LlamaEngine.open(gpa, path, .{
        .mtp_path = mtp_path,
        .load_mtp = s.mtp_drafts > 0,
    });
    errdefer engine.close();
    const vision = if (s.vision) gguf_files.findVisionSidecar(io, gpa, path) else null;
    defer if (vision) |p| gpa.free(p);
    if (vision) |p| {
        log.info("[llama] vision projector: {s}\n", .{p});
        // A projector that does not attach costs the images, never the model —
        // the same policy as a failed MTP head. A stray or mismatched mmproj
        // beside the GGUF must not brick a working text model.
        engine.attachVision(p) catch log.warn("[llama] vision projector did not attach; serving text-only: {s}\n", .{p});
    }
    log.info("[llama] engine ready (EOS={d}, n_vocab={d}, vision={})\n", .{ engine.eosToken(), engine.nVocab(), engine.hasVision() });
    return engine;
}

/// `engine`'s context of `s.seqs` sequences of `ctx_size` tokens each. An allocation that fails raises the
/// bridge's error and keeps nothing.
pub fn openContext(comptime bridge: type, engine: *bridge.LlamaEngine, s: Settings, ctx_size: u32) !*bridge.LlamaContext {
    const ctx = try engine.createContext(.{
        .ctx_size = @intCast(ctx_size),
        .n_seq = s.seqs,
        .type_k = s.kv_quant.ggmlType(),
        .type_v = s.kv_quant.ggmlType(),
        .ubatch = s.ubatch,
        .mtp_drafts = s.mtp_drafts,
    });
    log.info("[llama] context: {d} sequences x {d} tokens, KV {s}, MTP drafts {d}\n", .{
        ctx.seqs.len, ctx_size, s.kv_quant.label(), ctx.mtpDrafts(),
    });
    return ctx;
}
