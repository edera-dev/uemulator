/* Draws one frame whose way up cannot be mistaken, through Mesa's virgl driver on KMS (EGL on a
 * GBM surface, as eglclear), and checks it from the guest with glReadPixels. The Y orientation
 * check of docs/plans/25-gpu-3d.md, built and run by hack/gpu/image.py (`gpu.run=orient`).
 *
 * What a correct host shows, and the screenshot must match:
 *
 *   - the top half red, the bottom half blue: scissored clears, GL's window y >= h/2 being the top;
 *   - in the left half, a quad textured from a 1x2 glTexImage2D upload whose first row in memory
 *     (t = 0, GL's bottom) is green and second white: green below, white above. It is drawn with
 *     back faces culled and wound counter-clockwise, so it vanishes if the host gets the front
 *     face of a window-system draw wrong;
 *   - in the right half, the same quad textured from an 8x8 framebuffer object cleared green with
 *     its top half (y >= 4) drawn white by a culled, counter-clockwise quad: green below, white
 *     above, or all green if the host gets the front face of an FBO draw wrong;
 *   - nothing magenta: a clockwise quad in the middle of the top half must be culled.
 *
 * glReadPixels reads the frame back before it is shown (a TRANSFER_FROM_HOST of the window
 * buffer) and prints each probe with what GL says it must be: y = 0 is the bottom row, blue.
 * Then "ORIENT done" (or "ORIENT failed" after the probes if any is wrong), and the frame stays
 * on screen until killed. */
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <fcntl.h>
#include <gbm.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#define CARD "/dev/dri/card0"
/* The framebuffer object's side; its top half is rows FBO_SIZE / 2 and up. */
#define FBO_SIZE 8

static void fail(const char *what) {
    fprintf(stderr, "ORIENT failed: %s (EGL error 0x%x, GL error 0x%x)\n", what, eglGetError(),
            glGetError());
    exit(1);
}

static const char *VERTEX_SHADER =
    "attribute vec2 position;\n"
    "attribute vec2 texcoord;\n"
    "varying vec2 v_texcoord;\n"
    "void main() {\n"
    "    v_texcoord = texcoord;\n"
    "    gl_Position = vec4(position, 0.0, 1.0);\n"
    "}\n";

static const char *FRAGMENT_SHADER =
    "precision mediump float;\n"
    "varying vec2 v_texcoord;\n"
    "uniform sampler2D sampler;\n"
    "uniform bool textured;\n"
    "uniform vec4 solid;\n"
    "void main() {\n"
    "    gl_FragColor = textured ? texture2D(sampler, v_texcoord) : solid;\n"
    "}\n";

static GLuint compile(GLenum type, const char *source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, NULL);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(shader, sizeof log, NULL, log);
        fprintf(stderr, "%s", log);
        fail("compile");
    }
    return shader;
}

static GLint position_attribute, texcoord_attribute, textured_uniform, solid_uniform;

/* A quad from (left, bottom) to (right, top) in clip space, texture coordinates 0 at its bottom
 * and 1 at its top. Counter-clockwise (GL's front) unless `clockwise`. */
static void quad(float left, float bottom, float right, float top, int clockwise) {
    float counter[] = {left, bottom, 0, 0, right, bottom, 1, 0, right, top, 1, 1, left, top, 0, 1};
    float reversed[] = {left, bottom, 0, 0, left, top, 0, 1, right, top, 1, 1, right, bottom, 1, 0};
    const float *vertices = clockwise ? reversed : counter;
    glVertexAttribPointer(position_attribute, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), vertices);
    glVertexAttribPointer(texcoord_attribute, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float),
                          vertices + 2);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
}

static void solid(float r, float g, float b) {
    glUniform1i(textured_uniform, 0);
    glUniform4f(solid_uniform, r, g, b, 1);
}

static int failures;

static void probe(const char *what, int x, int y, const unsigned char expected[3]) {
    unsigned char pixel[4] = {0};
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);
    int ok = 1;
    for (int i = 0; i < 3; i++)
        ok &= abs(pixel[i] - expected[i]) < 8;
    failures += !ok;
    printf("ORIENT probe %-28s (%4d, %4d): %3u %3u %3u, want %3u %3u %3u %s\n", what, x, y,
           pixel[0], pixel[1], pixel[2], expected[0], expected[1], expected[2],
           ok ? "ok" : "WRONG");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);

    int fd = open(CARD, O_RDWR | O_CLOEXEC);
    if (fd < 0) fail("open " CARD);
    drmModeRes *resources = drmModeGetResources(fd);
    if (!resources) fail("drmModeGetResources");
    drmModeConnector *connector = NULL;
    for (int i = 0; i < resources->count_connectors && !connector; i++) {
        drmModeConnector *candidate = drmModeGetConnector(fd, resources->connectors[i]);
        if (candidate && candidate->connection == DRM_MODE_CONNECTED && candidate->count_modes > 0)
            connector = candidate;
    }
    if (!connector) fail("no connected connector");
    drmModeModeInfo mode = connector->modes[0];
    uint32_t crtc = resources->crtcs[0];
    int width = mode.hdisplay, height = mode.vdisplay;
    printf("ORIENT mode %dx%d\n", width, height);

    struct gbm_device *gbm = gbm_create_device(fd);
    if (!gbm) fail("gbm_create_device");
    struct gbm_surface *surface = gbm_surface_create(
        gbm, width, height, GBM_FORMAT_XRGB8888, GBM_BO_USE_SCANOUT | GBM_BO_USE_RENDERING);
    if (!surface) fail("gbm_surface_create");
    EGLDisplay display = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm, NULL);
    EGLint major, minor;
    if (display == EGL_NO_DISPLAY || !eglInitialize(display, &major, &minor)) fail("eglInitialize");
    if (!eglBindAPI(EGL_OPENGL_ES_API)) fail("eglBindAPI");
    static const EGLint config_attributes[] = {
        EGL_SURFACE_TYPE, EGL_WINDOW_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_NONE,
    };
    EGLConfig configs[64];
    EGLint count = 0;
    eglChooseConfig(display, config_attributes, configs, 64, &count);
    EGLConfig config = NULL;
    for (int i = 0; i < count && !config; i++) {
        EGLint visual;
        if (eglGetConfigAttrib(display, configs[i], EGL_NATIVE_VISUAL_ID, &visual) &&
            visual == GBM_FORMAT_XRGB8888)
            config = configs[i];
    }
    if (!config) fail("no XRGB8888 config");
    static const EGLint context_attributes[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
    EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, context_attributes);
    if (context == EGL_NO_CONTEXT) fail("eglCreateContext");
    EGLSurface window = eglCreateWindowSurface(display, config, (EGLNativeWindowType)surface, NULL);
    if (window == EGL_NO_SURFACE) fail("eglCreateWindowSurface");
    if (!eglMakeCurrent(display, window, window, context)) fail("eglMakeCurrent");
    printf("ORIENT GL_RENDERER: %s\n", (const char *)glGetString(GL_RENDERER));

    GLuint program = glCreateProgram();
    glAttachShader(program, compile(GL_VERTEX_SHADER, VERTEX_SHADER));
    glAttachShader(program, compile(GL_FRAGMENT_SHADER, FRAGMENT_SHADER));
    glLinkProgram(program);
    GLint linked = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (!linked) fail("link");
    glUseProgram(program);
    position_attribute = glGetAttribLocation(program, "position");
    texcoord_attribute = glGetAttribLocation(program, "texcoord");
    textured_uniform = glGetUniformLocation(program, "textured");
    solid_uniform = glGetUniformLocation(program, "solid");
    glUniform1i(glGetUniformLocation(program, "sampler"), 0);
    glEnableVertexAttribArray(position_attribute);
    glEnableVertexAttribArray(texcoord_attribute);
    glCullFace(GL_BACK);
    glFrontFace(GL_CCW);

    /* Row 0 in memory is t = 0, GL's bottom: green; row 1 white. */
    static const unsigned char upload[] = {0, 255, 0, 255, 255, 255, 255, 255};
    GLuint uploaded;
    glGenTextures(1, &uploaded);
    glBindTexture(GL_TEXTURE_2D, uploaded);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, upload);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    /* The framebuffer object: green, then its top half white through a culled front face. */
    GLuint rendered, framebuffer;
    glGenTextures(1, &rendered);
    glBindTexture(GL_TEXTURE_2D, rendered);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, FBO_SIZE, FBO_SIZE, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glGenFramebuffers(1, &framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rendered, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("FBO");
    glViewport(0, 0, FBO_SIZE, FBO_SIZE);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_CULL_FACE);
    solid(1, 1, 1);
    quad(-1, 0, 1, 1, 0);
    glDisable(GL_CULL_FACE);
    static const unsigned char green[] = {0, 255, 0}, white[] = {255, 255, 255},
                               red[] = {255, 0, 0}, blue[] = {0, 0, 255};
    probe("FBO bottom row", FBO_SIZE / 2, 0, green);
    probe("FBO top row", FBO_SIZE / 2, FBO_SIZE - 1, white);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, width, height);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, height / 2, width, height - height / 2);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glScissor(0, 0, width, height / 2);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);

    glEnable(GL_CULL_FACE);
    glUniform1i(textured_uniform, 1);
    glBindTexture(GL_TEXTURE_2D, uploaded);
    quad(-0.75f, -0.5f, -0.25f, 0.5f, 0);
    glBindTexture(GL_TEXTURE_2D, rendered);
    quad(0.25f, -0.5f, 0.75f, 0.5f, 0);
    solid(1, 0, 1);
    quad(-0.1f, 0.6f, 0.1f, 0.9f, 1);
    glDisable(GL_CULL_FACE);

    /* Quarter and three-quarter heights fall inside the quads (y from h/4 to 3h/4), clear of
     * their middle row. */
    probe("bottom-left corner", 2, 2, blue);
    probe("top-left corner", 2, height - 3, red);
    probe("left quad, lower part", width / 4, height * 3 / 8, green);
    probe("left quad, upper part", width / 4, height * 5 / 8, white);
    probe("right quad, lower part", width * 3 / 4, height * 3 / 8, green);
    probe("right quad, upper part", width * 3 / 4, height * 5 / 8, white);
    probe("culled clockwise quad", width / 2, height * 3 / 4, red);

    if (!eglSwapBuffers(display, window)) fail("eglSwapBuffers");
    struct gbm_bo *bo = gbm_surface_lock_front_buffer(surface);
    if (!bo) fail("gbm_surface_lock_front_buffer");
    uint32_t handles[4] = {gbm_bo_get_handle(bo).u32};
    uint32_t pitches[4] = {gbm_bo_get_stride(bo)};
    uint32_t offsets[4] = {0};
    uint32_t fb;
    if (drmModeAddFB2(fd, width, height, GBM_FORMAT_XRGB8888, handles, pitches, offsets, &fb, 0))
        fail("drmModeAddFB2");
    if (drmModeSetCrtc(fd, crtc, fb, 0, 0, &connector->connector_id, 1, &mode))
        fail("drmModeSetCrtc");
    if (failures)
        printf("ORIENT failed: %d probes wrong\n", failures);
    else
        printf("ORIENT done\n");
    pause();
    return 0;
}
