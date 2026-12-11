# wgpu-native
[![Matrix](https://img.shields.io/badge/Matrix-%23wgpu%3Amatrix.org-blueviolet.svg)](https://matrix.to/#/#wgpu:matrix.org)
[![Build Status](https://github.com/gfx-rs/wgpu-native/workflows/CI/badge.svg)](https://github.com/gfx-rs/wgpu-native/actions)

This is a native WebGPU implementation in Rust, based on [wgpu-core](https://github.com/gfx-rs/wgpu).
The bindings are based on the WebGPU-native header found at `ffi/webgpu-headers/webgpu.h` and wgpu-native specific items in `ffi/wgpu.h`

## Windows v31 fork

This branch pins wgpu-core, wgpu-types, wgpu-hal and Naga to 31.0.1.
It retains the v29.0.1.1 standard header and the released layout of
WGPUDeviceExtras. Rebuild consumers of the unreleased trunk layout. Chain
WGPUDeviceMemoryHintExtras separately for memory hints. The extension tag
0x0003F001 is local to this fork. API tracing remains disabled.

Set WGPU_NATIVE_VERSION to v31.0.1.1 before a release build. This is the
fork's ABI version. Initialize the webgpu-headers submodule before building.
For example, in a Visual Studio x64 developer prompt with libclang available,
run the following commands at the repository root.

~~~bat
set WGPU_NATIVE_VERSION=v31.0.1.1
cargo build --locked --release --lib
cl /nologo /std:c17 /W3 /WX /Iffi /Iffi\webgpu-headers tests\windows_contract.c /Fotarget\release\contract.obj /Fetarget\release\contract.exe /link target\release\wgpu_native.dll.lib user32.lib
target\release\contract.exe
~~~

The Windows test uses D3D12 and a hidden window. It checks guarded descriptor
layout, real queue work, partial remaps, cancellation during callbacks, scope
errors, repeated surface acquisition, device release and report counts.
Select D3D12 with forceFallbackAdapter enabled to exercise Windows software
rendering. Check for a CPU adapter before relying on this route. The Win32
graphics pipeline requires pointer-sized alignment of D3D12 subobjects in
wgpu-hal 31.0.1. The stock dependency assumes eight bytes on both targets.

### Behavior and limits

- C handles retain typed core resources. Report counts describe live logical
  resources and peak usage per instance. See WGPURegistryReport in ffi/wgpu.h.
- A failed wgpuQueueSubmitForIndex returns zero. Device scopes use the core
  per-thread stack. The existing native poll and callback model remains in
  use. Future waiting and the other stubs in src/unimplemented.rs are outside
  this port.
- Returned mapped pointers refer to aligned host storage until unmap, destroy
  or release. Writable ranges commit on unmap. Use GetConstMappedRange for
  readback. Overlapping ranges involving a writable pointer fail. Standard
  MAP_WRITE buffers retain a CPU mirror up to the highest mapped byte, so
  partial updates preserve prior content without reading write-only memory.
  MappablePrimaryBuffers is unavailable because GPU writes would invalidate
  that mirror. Copies add memory and bandwidth costs.
- The release checks target Windows. Metal, mobile, Linux and browser
  execution require separate validation.

# Bindings

> [!NOTE]
> *This list is also available on the [wgpu website](https://wgpu.rs/#bindings).*

- [gfx-rs/wgpu-rs](https://github.com/gfx-rs/wgpu/tree/master/wgpu) - idiomatic Rust wrapper with [a few more examples](https://github.com/gfx-rs/wgpu/tree/master/wgpu/examples) to get a feel of the API
- [pygfx/wgpu-py](https://github.com/pygfx/wgpu-py) - Python wrapper
- [trivaxy/wgpu.NET](https://github.com/trivaxy/WGPU.NET) - Raw .NET bindings with optional wrappers
- [dotnet/Silk.NET](https://github.com/dotnet/Silk.NET) - Raw .NET bindings
- [Alimer.Bindings.WebGPU](https://github.com/amerkoleci/Alimer.Bindings.WebGPU) - Cross platform .NET bindings for WebGPU
- [wgpu.cr](https://github.com/chances/wgpu-crystal) - Crystal wrapper
- [bindc-wgpu](https://github.com/gecko0307/bindbc-wgpu) - D wrapper ([package](https://code.dlang.org/packages/bindbc-wgpu))
- [porky11/wgpu](https://gitlab.com/scopes-libraries/wgpu) - experimental [Scopes](http://scopes.rocks) wrapper
- [cshenton/WebGPU.jl](https://github.com/cshenton/WebGPU.jl) - experimental Julia wrapper
- [dvijaha/WGPUNative.jl](https://github.com/dvijaha/WGPUNative.jl) - stable Julia wrapper
- [kgpu/wgpuj](https://github.com/kgpu/kgpu/tree/master/wgpuj) - Java/Kotlin wrapper
- [club-doki7/vulkan4j](https://github.com/club-doki7/vulkan4j) - Java wrapper (FFM-based)
- [xpenatan/jWebGPU](https://github.com/xpenatan/jWebGPU) / [gdx-webgpu](https://github.com/MonstrousSoftware/gdx-webgpu) - Java/TeaVM wrapper for libGDX
- [wgpu4k/wgpu4k](https://github.com/wgpu4k/wgpu4k) / [wgpu4k/wgpu4k-native](https://github.com/wgpu4k/wgpu4k-native) - Kotlin/Multiplatform wrappers
- [karmakrafts/Multiplatform wgpu](https://git.karmakrafts.dev/kk/multiplatform-wgpu) - Kotlin/Native wrapper
- [go-webgpu/webgpu](https://github.com/go-webgpu/webgpu) - Go wrapper (Zero-CGO)
- [WebGPU-C++](https://github.com/eliemichel/WebGPU-Cpp) - Auto-generated C++ wrapper (developed for the [Learn WebGPU native](https://eliemichel.github.io/LearnWebGPU) course)
- [jai_wgpu_native](https://github.com/SogoCZE/jai_wgpu_native) - Raw Jai bindings
- [wgpu-mojo](https://github.com/Hundo1018/wgpu-mojo) - Mojo bindings for wgpu-native
- [WebGPU::Direct](https://github.com/atrodo/WebGPU-Direct) - Perl wrapper ([package](https://metacpan.org/pod/WebGPU::Direct))
- [bronter/wgpu_native_zig](https://github.com/bronter/wgpu_native_zig) - Zig wrapper

## Pre-built binaries

Automated 32 and 64-bit builds for MacOS, Windows and Linux are available as Github [releases](https://github.com/gfx-rs/wgpu-native/releases). Details can be found in the  [Binary Releases](https://github.com/gfx-rs/wgpu-native/wiki/Binary-Releases) page in the wiki.

## Usage

This repository contains C-language examples that link to the native library targets and perform basic rendering and computation. Please refer to our [Getting Started](https://github.com/gfx-rs/wgpu-native/wiki/Getting-Started) page at the wiki for more information.

There's also a (small) [contributor guide](https://github.com/gfx-rs/wgpu-native/wiki/Contributing).

## Minimum Supported Rust Version

The minimum supported Rust version (MSRV) for wgpu-native is **1.87**. MSRV bumps are considered breaking changes.

## Infrastructure Sponsors

<a href="https://www.blacksmith.sh"><img width="100%" src=".github/blacksmith-powered.webp" alt="CI powered by Blacksmith"></a>
