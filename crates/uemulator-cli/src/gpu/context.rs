//! A headless GL context for the render thread: no window and no surface, every picture goes to
//! a framebuffer object and comes back by readback (`present.rs`). Made with the platform's own
//! API through a few FFI calls rather than a windowing crate, since nothing is ever shown:
//!
//! - macOS: CGL, a 4.1 core profile (3.2 core when 4.1 is refused). macOS has no GLES and its
//!   desktop GL lacks `ARB_ES3_compatibility`, so shaders are GLSL 3.30 (`Dialect::Glsl330`).
//! - Linux and the BSDs: EGL on Mesa's surfaceless platform (the default display where that
//!   platform is missing), GLES 3.0 first (`Dialect::Gles300`, what the web page's WebGL2 runs),
//!   desktop 3.3 core otherwise. `libEGL.so.1` is opened at run time, so a host without it
//!   still runs every 2D machine.
//! - Windows: WGL on a hidden window's device context (WGL cannot make a context current
//!   without one), desktop 3.3 core through `WGL_ARB_create_context_profile`.
//!
//! The context is current on the thread that made it and must be dropped there.

use uemulator_virgl::tgsi::Dialect;

/// A current GL context and the `glow` functions loaded for it.
pub(super) struct GlContext {
    pub gl: glow::Context,
    pub dialect: Dialect,
    /// What the context was asked for, for the startup line ("OpenGL 4.1 core").
    pub kind: &'static str,
    /// Destroys the native context after `gl`; declared last so it drops last.
    native: platform::Native,
}

impl GlContext {
    /// Makes a context current on the calling thread, or says why none could be made.
    pub fn create() -> Result<GlContext, String> {
        let (native, dialect, kind) = platform::Native::create()?;
        // Safety: the context is current on this thread, and the loader returns null for what it
        // does not have, which `glow` treats as an absent function.
        let gl =
            unsafe { glow::Context::from_loader_function_cstr(|name| native.proc_address(name)) };
        Ok(GlContext {
            gl,
            dialect,
            kind,
            native,
        })
    }

    /// An entry point `glow` has no wrapper for; null when the context lacks it.
    pub fn proc_address(&self, name: &std::ffi::CStr) -> *const std::ffi::c_void {
        self.native.proc_address(name)
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use std::ffi::{CStr, c_void};
    use uemulator_virgl::tgsi::Dialect;

    type PixelFormat = *mut c_void;
    type Context = *mut c_void;

    // CGLTypes.h.
    const PFA_ACCELERATED: i32 = 73;
    const PFA_ALLOW_OFFLINE_RENDERERS: i32 = 96;
    const PFA_OPENGL_PROFILE: i32 = 99;
    const PROFILE_GL4_CORE: i32 = 0x4100;
    const PROFILE_GL3_CORE: i32 = 0x3200;
    const NO_ERROR: i32 = 0;

    #[link(name = "OpenGL", kind = "framework")]
    unsafe extern "C" {
        fn CGLChoosePixelFormat(
            attributes: *const i32,
            format: *mut PixelFormat,
            count: *mut i32,
        ) -> i32;
        fn CGLDestroyPixelFormat(format: PixelFormat) -> i32;
        fn CGLCreateContext(format: PixelFormat, share: Context, context: *mut Context) -> i32;
        fn CGLSetCurrentContext(context: Context) -> i32;
        fn CGLDestroyContext(context: Context) -> i32;
    }

    pub struct Native {
        context: Context,
    }

    impl Native {
        pub fn create() -> Result<(Native, Dialect, &'static str), String> {
            for (profile, kind) in [
                (PROFILE_GL4_CORE, "OpenGL 4.1 core"),
                (PROFILE_GL3_CORE, "OpenGL 3.2 core"),
            ] {
                // Offline renderers: on a Mac with two GPUs the integrated one is enough and
                // keeps the discrete one asleep.
                let attributes = [
                    PFA_OPENGL_PROFILE,
                    profile,
                    PFA_ACCELERATED,
                    PFA_ALLOW_OFFLINE_RENDERERS,
                    0,
                ];
                let mut format: PixelFormat = std::ptr::null_mut();
                let mut count = 0;
                // Safety: the attribute list ends in 0 and the out pointers are valid.
                let chosen =
                    unsafe { CGLChoosePixelFormat(attributes.as_ptr(), &mut format, &mut count) };
                if chosen != NO_ERROR || format.is_null() {
                    continue;
                }
                let mut context: Context = std::ptr::null_mut();
                // Safety: `format` came from CGL and is released right after.
                let created =
                    unsafe { CGLCreateContext(format, std::ptr::null_mut(), &mut context) };
                unsafe { CGLDestroyPixelFormat(format) };
                if created != NO_ERROR || context.is_null() {
                    continue;
                }
                let native = Native { context };
                // Safety: a context CGL just made.
                if unsafe { CGLSetCurrentContext(context) } != NO_ERROR {
                    continue;
                }
                return Ok((native, Dialect::Glsl330, kind));
            }
            Err("CGL has no accelerated OpenGL 3.2 or 4.1 core profile".into())
        }

        pub fn proc_address(&self, name: &CStr) -> *const c_void {
            // The framework is linked, so its entry points are in the default namespace.
            // Safety: `name` is NUL-terminated.
            unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) as *const c_void }
        }
    }

    impl Drop for Native {
        fn drop(&mut self) {
            // Safety: the context is ours and current on this thread.
            unsafe {
                CGLSetCurrentContext(std::ptr::null_mut());
                CGLDestroyContext(self.context);
            }
        }
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
mod platform {
    use std::ffi::{CStr, c_void};
    use uemulator_virgl::tgsi::Dialect;

    type Display = *mut c_void;
    type Config = *mut c_void;
    type EglContext = *mut c_void;

    // egl.h and eglext.h.
    const NONE: i32 = 0x3038;
    const RENDERABLE_TYPE: i32 = 0x3040;
    const OPENGL_ES3_BIT: i32 = 0x40;
    const OPENGL_BIT: i32 = 0x8;
    const OPENGL_ES_API: u32 = 0x30A0;
    const OPENGL_API: u32 = 0x30A2;
    const CONTEXT_MAJOR_VERSION: i32 = 0x3098;
    const CONTEXT_MINOR_VERSION: i32 = 0x30FB;
    const CONTEXT_OPENGL_PROFILE_MASK: i32 = 0x30FD;
    const CONTEXT_OPENGL_CORE_PROFILE_BIT: i32 = 0x1;
    const PLATFORM_SURFACELESS_MESA: u32 = 0x31DD;
    const TRUE: u32 = 1;

    /// What the library is called on every distribution (the unversioned name is only in the
    /// development package).
    const LIBRARY: &CStr = c"libEGL.so.1";

    type GetProcAddress = unsafe extern "C" fn(*const libc::c_char) -> *const c_void;
    type GetPlatformDisplay = unsafe extern "C" fn(u32, *mut c_void, *const isize) -> Display;
    type GetDisplay = unsafe extern "C" fn(*mut c_void) -> Display;
    type Initialize = unsafe extern "C" fn(Display, *mut i32, *mut i32) -> u32;
    type Terminate = unsafe extern "C" fn(Display) -> u32;
    type BindApi = unsafe extern "C" fn(u32) -> u32;
    type ChooseConfig =
        unsafe extern "C" fn(Display, *const i32, *mut Config, i32, *mut i32) -> u32;
    type CreateContext =
        unsafe extern "C" fn(Display, Config, EglContext, *const i32) -> EglContext;
    type DestroyContext = unsafe extern "C" fn(Display, EglContext) -> u32;
    type MakeCurrent = unsafe extern "C" fn(Display, *mut c_void, *mut c_void, EglContext) -> u32;

    struct Egl {
        get_proc_address: GetProcAddress,
        get_display: GetDisplay,
        initialize: Initialize,
        terminate: Terminate,
        bind_api: BindApi,
        choose_config: ChooseConfig,
        create_context: CreateContext,
        destroy_context: DestroyContext,
        make_current: MakeCurrent,
    }

    pub struct Native {
        egl: Egl,
        display: Display,
        context: EglContext,
    }

    /// One entry point of `library`, as `T` (an `unsafe extern "C" fn`).
    unsafe fn symbol<T>(library: *mut c_void, name: &CStr) -> Result<T, String> {
        let address = unsafe { libc::dlsym(library, name.as_ptr()) };
        if address.is_null() {
            return Err(format!("libEGL has no {}", name.to_string_lossy()));
        }
        // Safety: `T` is a function pointer type of the entry point's signature.
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&address) })
    }

    impl Native {
        pub fn create() -> Result<(Native, Dialect, &'static str), String> {
            // Safety: dlopen with a NUL-terminated name; the handle is never closed, as the
            // functions taken from it live as long as the process.
            let library = unsafe { libc::dlopen(LIBRARY.as_ptr(), libc::RTLD_NOW) };
            if library.is_null() {
                return Err("cannot load libEGL.so.1".into());
            }
            let egl = unsafe {
                Egl {
                    get_proc_address: symbol(library, c"eglGetProcAddress")?,
                    get_display: symbol(library, c"eglGetDisplay")?,
                    initialize: symbol(library, c"eglInitialize")?,
                    terminate: symbol(library, c"eglTerminate")?,
                    bind_api: symbol(library, c"eglBindAPI")?,
                    choose_config: symbol(library, c"eglChooseConfig")?,
                    create_context: symbol(library, c"eglCreateContext")?,
                    destroy_context: symbol(library, c"eglDestroyContext")?,
                    make_current: symbol(library, c"eglMakeCurrent")?,
                }
            };
            let display = unsafe { open_display(&egl) };
            if display.is_null() {
                return Err("EGL has no display".into());
            }
            let (mut major, mut minor) = (0, 0);
            if unsafe { (egl.initialize)(display, &mut major, &mut minor) } != TRUE {
                return Err("eglInitialize failed".into());
            }
            let attempts: [(u32, i32, &[i32], Dialect, &'static str); 2] = [
                (
                    OPENGL_ES_API,
                    OPENGL_ES3_BIT,
                    &[CONTEXT_MAJOR_VERSION, 3, NONE],
                    Dialect::Gles300,
                    "OpenGL ES 3.0",
                ),
                (
                    OPENGL_API,
                    OPENGL_BIT,
                    &[
                        CONTEXT_MAJOR_VERSION,
                        3,
                        CONTEXT_MINOR_VERSION,
                        3,
                        CONTEXT_OPENGL_PROFILE_MASK,
                        CONTEXT_OPENGL_CORE_PROFILE_BIT,
                        NONE,
                    ],
                    Dialect::Glsl330,
                    "OpenGL 3.3 core",
                ),
            ];
            for (api, renderable, context_attributes, dialect, kind) in attempts {
                if unsafe { (egl.bind_api)(api) } != TRUE {
                    continue;
                }
                // Any config of the API: the context renders only into framebuffer objects, so
                // it never needs a surface, and with `EGL_KHR_surfaceless_context` (Mesa has it
                // everywhere) it is made current without one.
                let config_attributes = [RENDERABLE_TYPE, renderable, NONE];
                let mut config: Config = std::ptr::null_mut();
                let mut count = 0;
                let chosen = unsafe {
                    (egl.choose_config)(
                        display,
                        config_attributes.as_ptr(),
                        &mut config,
                        1,
                        &mut count,
                    )
                };
                if chosen != TRUE || count == 0 {
                    continue;
                }
                let context = unsafe {
                    (egl.create_context)(
                        display,
                        config,
                        std::ptr::null_mut(),
                        context_attributes.as_ptr(),
                    )
                };
                if context.is_null() {
                    continue;
                }
                let current = unsafe {
                    (egl.make_current)(display, std::ptr::null_mut(), std::ptr::null_mut(), context)
                };
                if current != TRUE {
                    unsafe { (egl.destroy_context)(display, context) };
                    continue;
                }
                return Ok((
                    Native {
                        egl,
                        display,
                        context,
                    },
                    dialect,
                    kind,
                ));
            }
            unsafe { (egl.terminate)(display) };
            Err("EGL made neither an OpenGL ES 3.0 nor an OpenGL 3.3 core context".into())
        }

        pub fn proc_address(&self, name: &CStr) -> *const c_void {
            // Safety: `name` is NUL-terminated.
            unsafe { (self.egl.get_proc_address)(name.as_ptr()) }
        }
    }

    /// Mesa's surfaceless platform needs no X or Wayland server, which a headless host (or a
    /// terminal over SSH) lacks; other EGLs get their default display.
    unsafe fn open_display(egl: &Egl) -> Display {
        let get_platform_display =
            unsafe { (egl.get_proc_address)(c"eglGetPlatformDisplayEXT".as_ptr()) };
        if !get_platform_display.is_null() {
            // Safety: the extension's signature.
            let get_platform_display: GetPlatformDisplay =
                unsafe { std::mem::transmute(get_platform_display) };
            let display = unsafe {
                get_platform_display(
                    PLATFORM_SURFACELESS_MESA,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                )
            };
            if !display.is_null() {
                return display;
            }
        }
        unsafe { (egl.get_display)(std::ptr::null_mut()) }
    }

    impl Drop for Native {
        fn drop(&mut self) {
            unsafe {
                (self.egl.make_current)(
                    self.display,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                );
                (self.egl.destroy_context)(self.display, self.context);
                (self.egl.terminate)(self.display);
            }
        }
    }
}

#[cfg(windows)]
mod platform {
    use std::ffi::{CStr, c_void};
    use uemulator_virgl::tgsi::Dialect;
    use windows_sys::Win32::Foundation::{HMODULE, HWND};
    use windows_sys::Win32::Graphics::Gdi::{GetDC, HDC, ReleaseDC};
    use windows_sys::Win32::Graphics::OpenGL::{
        ChoosePixelFormat, HGLRC, PFD_DOUBLEBUFFER, PFD_DRAW_TO_WINDOW, PFD_MAIN_PLANE,
        PFD_SUPPORT_OPENGL, PFD_TYPE_RGBA, PIXELFORMATDESCRIPTOR, SetPixelFormat, wglCreateContext,
        wglDeleteContext, wglGetProcAddress, wglMakeCurrent,
    };
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleHandleW, GetProcAddress, LoadLibraryA,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CS_OWNDC, CreateWindowExW, DefWindowProcW, DestroyWindow, RegisterClassW, WNDCLASSW,
        WS_OVERLAPPEDWINDOW,
    };

    // WGL_ARB_create_context and WGL_ARB_create_context_profile.
    const CONTEXT_MAJOR_VERSION: i32 = 0x2091;
    const CONTEXT_MINOR_VERSION: i32 = 0x2092;
    const CONTEXT_PROFILE_MASK: i32 = 0x9126;
    const CONTEXT_CORE_PROFILE_BIT: i32 = 0x1;
    const COLOR_BITS: u8 = 32;

    type CreateContextAttribs = unsafe extern "system" fn(HDC, HGLRC, *const i32) -> HGLRC;

    pub struct Native {
        window: HWND,
        device: HDC,
        context: HGLRC,
        opengl32: HMODULE,
    }

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }

    impl Native {
        pub fn create() -> Result<(Native, Dialect, &'static str), String> {
            unsafe {
                let instance = GetModuleHandleW(std::ptr::null());
                let class_name = wide("uemulator-gl");
                let class = WNDCLASSW {
                    style: CS_OWNDC,
                    lpfnWndProc: Some(DefWindowProcW),
                    hInstance: instance,
                    lpszClassName: class_name.as_ptr(),
                    ..std::mem::zeroed()
                };
                // A second render thread finds the class registered already, which is fine.
                RegisterClassW(&class);
                // Never shown: WGL needs a window's device context to make anything current.
                let window = CreateWindowExW(
                    0,
                    class_name.as_ptr(),
                    class_name.as_ptr(),
                    WS_OVERLAPPEDWINDOW,
                    0,
                    0,
                    1,
                    1,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    instance,
                    std::ptr::null(),
                );
                if window.is_null() {
                    return Err("cannot create the hidden window WGL needs".into());
                }
                let device = GetDC(window);
                let descriptor = PIXELFORMATDESCRIPTOR {
                    nSize: size_of::<PIXELFORMATDESCRIPTOR>() as u16,
                    nVersion: 1,
                    dwFlags: PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER,
                    iPixelType: PFD_TYPE_RGBA,
                    cColorBits: COLOR_BITS,
                    iLayerType: PFD_MAIN_PLANE as u8,
                    ..std::mem::zeroed()
                };
                let mut native = Native {
                    window,
                    device,
                    context: std::ptr::null_mut(),
                    opengl32: LoadLibraryA(c"opengl32.dll".as_ptr().cast()),
                };
                let format = ChoosePixelFormat(device, &descriptor);
                if format == 0 || SetPixelFormat(device, format, &descriptor) == 0 {
                    return Err("no OpenGL pixel format".into());
                }
                // `wglCreateContextAttribsARB` is only found with some context current.
                let legacy = wglCreateContext(device);
                if legacy.is_null() || wglMakeCurrent(device, legacy) == 0 {
                    return Err("wglCreateContext failed".into());
                }
                let create_attribs =
                    wglGetProcAddress(c"wglCreateContextAttribsARB".as_ptr().cast());
                let context = match create_attribs {
                    Some(create_attribs) => {
                        let create_attribs: CreateContextAttribs =
                            std::mem::transmute(create_attribs);
                        let attributes = [
                            CONTEXT_MAJOR_VERSION,
                            3,
                            CONTEXT_MINOR_VERSION,
                            3,
                            CONTEXT_PROFILE_MASK,
                            CONTEXT_CORE_PROFILE_BIT,
                            0,
                        ];
                        create_attribs(device, std::ptr::null_mut(), attributes.as_ptr())
                    }
                    None => std::ptr::null_mut(),
                };
                wglMakeCurrent(device, std::ptr::null_mut());
                wglDeleteContext(legacy);
                if context.is_null() || wglMakeCurrent(device, context) == 0 {
                    return Err("the driver has no OpenGL 3.3 core profile".into());
                }
                native.context = context;
                Ok((native, Dialect::Glsl330, "OpenGL 3.3 core"))
            }
        }

        pub fn proc_address(&self, name: &CStr) -> *const c_void {
            // `wglGetProcAddress` knows only what came after OpenGL 1.1; the rest is exported by
            // opengl32.dll itself. Some drivers return 1, 2, 3 or -1 for "absent".
            unsafe {
                if let Some(function) = wglGetProcAddress(name.as_ptr().cast()) {
                    let address = function as usize;
                    if !matches!(address, 1 | 2 | 3 | usize::MAX) {
                        return address as *const c_void;
                    }
                }
                GetProcAddress(self.opengl32, name.as_ptr().cast())
                    .map_or(std::ptr::null(), |function| function as *const c_void)
            }
        }
    }

    impl Drop for Native {
        fn drop(&mut self) {
            unsafe {
                wglMakeCurrent(self.device, std::ptr::null_mut());
                if !self.context.is_null() {
                    wglDeleteContext(self.context);
                }
                ReleaseDC(self.window, self.device);
                DestroyWindow(self.window);
            }
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod platform {
    use std::ffi::{CStr, c_void};
    use uemulator_virgl::tgsi::Dialect;

    pub enum Native {}

    impl Native {
        pub fn create() -> Result<(Native, Dialect, &'static str), String> {
            Err("no OpenGL context on this host".into())
        }

        pub fn proc_address(&self, _name: &CStr) -> *const c_void {
            match *self {}
        }
    }
}
