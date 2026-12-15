/*
 * gravity-sim: 2D N-body gravity simulation rendered with OpenGL.
 *
 * Window/context: raw Xlib + GLX (no GLFW/SDL needed).
 * Physics: direct O(N^2) summation, Plummer softening, leapfrog
 *          (kick-drift-kick) integrator, OpenMP-parallel force loop.
 *
 * Controls:
 *   1 / 2 / 3      scene: spiral galaxy / galaxy collision / binary + cloud
 *   Space          pause / resume
 *   R              reset current scene
 *   T              toggle trails
 *   + / -          simulation speed up / down
 *   Left drag      pan camera
 *   Mouse wheel    zoom
 *   Right click    drop a black hole at the cursor
 *   C              recenter camera on center of mass
 *   P              save screenshot.ppm
 *   Esc / Q        quit
 */
#define _DEFAULT_SOURCE
#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <GL/gl.h>
#include <GL/glx.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_BODIES 6000
#define TRAIL_LEN  24

/* ---------------------------------------------------------------- state */

typedef struct {
    int n;
    double x[MAX_BODIES], y[MAX_BODIES];
    double vx[MAX_BODIES], vy[MAX_BODIES];
    double ax[MAX_BODIES], ay[MAX_BODIES];
    double m[MAX_BODIES];
    float tx[MAX_BODIES][TRAIL_LEN], ty[MAX_BODIES][TRAIL_LEN];
    int trail_head, trail_count;
} World;

static World W;

static const double G = 1.0;
static const double SOFT2 = 0.5 * 0.5; /* softening length squared */
static double dt = 0.01;
static int substeps = 4;
static double sim_time = 0.0;

static int win_w = 1280, win_h = 800;
static double cam_x = 0, cam_y = 0, cam_zoom = 1.0; /* zoom: world units per pixel */
static int paused = 0, trails = 1, scene = 1;

/* ---------------------------------------------------------------- utils */

static double frand(void) { return rand() / (double)RAND_MAX; }

static double gauss(void) {
    double u = frand() + 1e-12, v = frand();
    return sqrt(-2.0 * log(u)) * cos(2.0 * M_PI * v);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int add_body(double x, double y, double vx, double vy, double m) {
    if (W.n >= MAX_BODIES) return -1;
    int i = W.n++;
    W.x[i] = x; W.y[i] = y; W.vx[i] = vx; W.vy[i] = vy; W.m[i] = m;
    W.ax[i] = W.ay[i] = 0;
    for (int k = 0; k < TRAIL_LEN; k++) { W.tx[i][k] = (float)x; W.ty[i][k] = (float)y; }
    return i;
}

/* ------------------------------------------------------------- physics */

static void compute_accel(void) {
    const int n = W.n;
    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < n; i++) {
        double xi = W.x[i], yi = W.y[i], ax = 0, ay = 0;
        for (int j = 0; j < n; j++) {
            double dx = W.x[j] - xi, dy = W.y[j] - yi;
            double r2 = dx * dx + dy * dy + SOFT2;
            double inv = 1.0 / sqrt(r2);
            double f = G * W.m[j] * inv * inv * inv;
            ax += f * dx; ay += f * dy;   /* j==i contributes 0 since dx=dy=0 */
        }
        W.ax[i] = ax; W.ay[i] = ay;
    }
}

static void step(double h) {
    const int n = W.n;
    for (int i = 0; i < n; i++) {          /* half kick + drift */
        W.vx[i] += 0.5 * h * W.ax[i];
        W.vy[i] += 0.5 * h * W.ay[i];
        W.x[i]  += h * W.vx[i];
        W.y[i]  += h * W.vy[i];
    }
    compute_accel();
    for (int i = 0; i < n; i++) {          /* half kick */
        W.vx[i] += 0.5 * h * W.ax[i];
        W.vy[i] += 0.5 * h * W.ay[i];
    }
    sim_time += h;
}

static void record_trails(void) {
    W.trail_head = (W.trail_head + 1) % TRAIL_LEN;
    if (W.trail_count < TRAIL_LEN) W.trail_count++;
    for (int i = 0; i < W.n; i++) {
        W.tx[i][W.trail_head] = (float)W.x[i];
        W.ty[i][W.trail_head] = (float)W.y[i];
    }
}

static void center_of_mass(double *cx, double *cy) {
    double mx = 0, my = 0, mt = 0;
    for (int i = 0; i < W.n; i++) { mx += W.m[i] * W.x[i]; my += W.m[i] * W.y[i]; mt += W.m[i]; }
    *cx = mt > 0 ? mx / mt : 0; *cy = mt > 0 ? my / mt : 0;
}

/* -------------------------------------------------------------- scenes */

/* Disk galaxy: central heavy mass + n stars on roughly circular orbits. */
static void make_galaxy(double cx, double cy, double vx, double vy,
                        int n, double core_mass, double rmax, int spin) {
    int first = W.n;
    add_body(cx, cy, vx, vy, core_mass);
    double star_mass = 0.02;
    for (int k = 0; k < n; k++) {
        double r = 4.0 + rmax * pow(frand(), 1.4);
        double a = 2.0 * M_PI * frand();
        add_body(cx + r * cos(a), cy + r * sin(a), 0, 0, star_mass);
    }
    /* circular velocity from enclosed mass */
    for (int i = first + 1; i < W.n; i++) {
        double dx = W.x[i] - cx, dy = W.y[i] - cy, r = sqrt(dx * dx + dy * dy);
        double menc = core_mass;
        for (int j = first + 1; j < W.n; j++) {
            double ex = W.x[j] - cx, ey = W.y[j] - cy;
            if (ex * ex + ey * ey < r * r) menc += W.m[j];
        }
        double v = sqrt(G * menc * r * r / pow(r * r + SOFT2, 1.5));
        W.vx[i] = vx - spin * v * dy / r;
        W.vy[i] = vy + spin * v * dx / r;
    }
}

static void load_scene(int s) {
    W.n = 0; W.trail_head = 0; W.trail_count = 0;
    sim_time = 0; cam_x = cam_y = 0;
    srand(42 + s);
    switch (s) {
    case 1:
        make_galaxy(0, 0, 0, 0, 3000, 1000.0, 120.0, 1);
        cam_zoom = 300.0 / win_h;
        break;
    case 2:
        make_galaxy(-85, -30, 1.8, 0.5, 1600, 700.0, 70.0, 1);
        make_galaxy( 85,  30, -1.8, -0.5, 1600, 700.0, 70.0, -1);
        cam_zoom = 420.0 / win_h;
        break;
    case 3: {
        /* binary of two heavy stars + a cold gas cloud that gets stirred */
        double M = 600, d = 20, v = sqrt(G * M / (4 * d)) ;
        add_body(-d, 0, 0, -v, M);
        add_body( d, 0, 0,  v, M);
        for (int k = 0; k < 2500; k++) {
            double r = 40 + 60 * frand(), a = 2 * M_PI * frand();
            double vc = sqrt(G * 2 * M / r) * (0.85 + 0.1 * gauss());
            add_body(r * cos(a), r * sin(a), -vc * sin(a), vc * cos(a), 0.01);
        }
        cam_zoom = 260.0 / win_h;
        break;
    }
    }
    compute_accel();
    for (int k = 0; k < TRAIL_LEN; k++) record_trails();
}

/* ------------------------------------------------------------ rendering */

static GLuint font_base = 0;

static void screen_to_world(int sx, int sy, double *wx, double *wy) {
    *wx = cam_x + (sx - win_w / 2.0) * cam_zoom;
    *wy = cam_y - (sy - win_h / 2.0) * cam_zoom;
}

static void speed_color(double v, float alpha) {
    /* blue (slow) -> white -> orange (fast) */
    float t = (float)fmin(v / 12.0, 1.0);
    float r = 0.35f + 0.65f * t, g = 0.55f + 0.3f * (1 - fabsf(t - 0.5f) * 2), b = 1.0f - 0.7f * t;
    glColor4f(r, g, b, alpha);
}

static void draw_text(float x, float y, const char *s) {
    if (!font_base) return;
    glRasterPos2f(x, y);
    glListBase(font_base - 32);
    glCallLists((GLsizei)strlen(s), GL_UNSIGNED_BYTE, s);
}

static void render(double fps) {
    glViewport(0, 0, win_w, win_h);
    glClearColor(0.01f, 0.01f, 0.03f, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    double hw = win_w * cam_zoom / 2, hh = win_h * cam_zoom / 2;
    glOrtho(cam_x - hw, cam_x + hw, cam_y - hh, cam_y + hh, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE);        /* additive glow */

    if (trails && W.trail_count > 1) {
        glBegin(GL_LINES);
        for (int i = 0; i < W.n; i++) {
            double v = sqrt(W.vx[i] * W.vx[i] + W.vy[i] * W.vy[i]);
            for (int k = 0; k < W.trail_count - 1; k++) {
                int a = (W.trail_head - k + TRAIL_LEN) % TRAIL_LEN;
                int b = (a - 1 + TRAIL_LEN) % TRAIL_LEN;
                float fade = 1.0f - (float)k / TRAIL_LEN;
                speed_color(v, 0.12f * fade);
                glVertex2f(W.tx[i][a], W.ty[i][a]);
                speed_color(v, 0.12f * (fade - 1.0f / TRAIL_LEN));
                glVertex2f(W.tx[i][b], W.ty[i][b]);
            }
        }
        glEnd();
    }

    glEnable(GL_POINT_SMOOTH);
    glPointSize(2.0f);
    glBegin(GL_POINTS);
    for (int i = 0; i < W.n; i++) {
        if (W.m[i] > 1.0) continue;
        double v = sqrt(W.vx[i] * W.vx[i] + W.vy[i] * W.vy[i]);
        speed_color(v, 0.85f);
        glVertex2d(W.x[i], W.y[i]);
    }
    glEnd();

    /* heavy bodies: big bright dots with a halo */
    for (int pass = 0; pass < 2; pass++) {
        glPointSize(pass == 0 ? 18.0f : 7.0f);
        glBegin(GL_POINTS);
        for (int i = 0; i < W.n; i++) {
            if (W.m[i] <= 1.0) continue;
            if (pass == 0) glColor4f(1.0f, 0.6f, 0.2f, 0.25f);
            else           glColor4f(1.0f, 0.95f, 0.8f, 1.0f);
            glVertex2d(W.x[i], W.y[i]);
        }
        glEnd();
    }

    /* HUD */
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, win_w, win_h, 0, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    char buf[256];
    glColor4f(0.8f, 0.9f, 1.0f, 0.9f);
    snprintf(buf, sizeof buf, "scene %d   bodies %d   t = %.1f   speed x%d   %.0f fps%s",
             scene, W.n, sim_time, substeps, fps, paused ? "   [PAUSED]" : "");
    draw_text(10, 20, buf);
    glColor4f(0.6f, 0.65f, 0.75f, 0.7f);
    draw_text(10, win_h - 12,
              "1/2/3 scene  space pause  R reset  T trails  +/- speed  drag pan  wheel zoom  right-click black hole  C center  P screenshot  Esc quit");
}

static void save_ppm(const char *path) {
    unsigned char *px = malloc((size_t)win_w * win_h * 3);
    if (!px) return;
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(GL_BACK);
    glReadPixels(0, 0, win_w, win_h, GL_RGB, GL_UNSIGNED_BYTE, px);
    FILE *f = fopen(path, "wb");
    if (f) {
        fprintf(f, "P6\n%d %d\n255\n", win_w, win_h);
        for (int y = win_h - 1; y >= 0; y--) fwrite(px + (size_t)y * win_w * 3, 1, (size_t)win_w * 3, f);
        fclose(f);
        printf("saved %s\n", path);
    }
    free(px);
}

/* ----------------------------------------------------------------- main */

int main(int argc, char **argv) {
    /* optional: --scene N   --shot FRAMES FILE.ppm (render, save, exit) */
    int shot_frames = -1; const char *shot_path = NULL;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "--scene") && a + 1 < argc) scene = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--shot") && a + 2 < argc) { shot_frames = atoi(argv[++a]); shot_path = argv[++a]; }
    }
    if (scene < 1 || scene > 3) scene = 1;

    Display *dpy = XOpenDisplay(NULL);
    if (!dpy) { fprintf(stderr, "Cannot open X display (is $DISPLAY set?)\n"); return 1; }

    int attr[] = { GLX_RGBA, GLX_DOUBLEBUFFER, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8,
                   GLX_BLUE_SIZE, 8, None };
    XVisualInfo *vi = glXChooseVisual(dpy, DefaultScreen(dpy), attr);
    if (!vi) { fprintf(stderr, "No suitable GLX visual\n"); return 1; }

    Window root = RootWindow(dpy, vi->screen);
    XSetWindowAttributes swa = {0};
    swa.colormap = XCreateColormap(dpy, root, vi->visual, AllocNone);
    swa.event_mask = ExposureMask | KeyPressMask | ButtonPressMask | ButtonReleaseMask |
                     PointerMotionMask | StructureNotifyMask;
    Window win = XCreateWindow(dpy, root, 0, 0, win_w, win_h, 0, vi->depth, InputOutput,
                               vi->visual, CWColormap | CWEventMask, &swa);
    XStoreName(dpy, win, "Gravity Simulation (N-body)");
    Atom wm_delete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(dpy, win, &wm_delete, 1);
    XMapWindow(dpy, win);

    GLXContext ctx = glXCreateContext(dpy, vi, NULL, GL_TRUE);
    glXMakeCurrent(dpy, win, ctx);

    /* vsync if available */
    typedef void (*SwapIntervalEXT)(Display *, GLXDrawable, int);
    SwapIntervalEXT swap_interval =
        (SwapIntervalEXT)glXGetProcAddress((const GLubyte *)"glXSwapIntervalEXT");
    if (swap_interval) swap_interval(dpy, win, shot_path ? 0 : 1); /* no vsync in --shot mode: hidden windows may never get vblank */

    XFontStruct *font = XLoadQueryFont(dpy, "fixed");
    if (font) { font_base = glGenLists(96); glXUseXFont(font->fid, 32, 96, font_base); }

    if (shot_path) printf("GL renderer: %s\n", (const char *)glGetString(GL_RENDERER));
    load_scene(scene);

    int want_shot = 0;
    int running = 1, dragging = 0, last_mx = 0, last_my = 0, frame = 0;
    double fps = 0, fps_t0 = now_sec();
    int fps_frames = 0;

    while (running) {
        double t0 = now_sec();
        while (XPending(dpy)) {
            XEvent ev;
            XNextEvent(dpy, &ev);
            /* --shot mode is non-interactive: ignore stray mouse/keyboard input */
            if (shot_path && (ev.type == KeyPress || ev.type == ButtonPress ||
                              ev.type == ButtonRelease || ev.type == MotionNotify)) continue;
            switch (ev.type) {
            case ConfigureNotify:
                win_w = ev.xconfigure.width; win_h = ev.xconfigure.height;
                break;
            case ClientMessage:
                if ((Atom)ev.xclient.data.l[0] == wm_delete) running = 0;
                break;
            case KeyPress: {
                KeySym k = XLookupKeysym(&ev.xkey, 0);
                if (k == XK_Escape || k == XK_q) running = 0;
                else if (k == XK_space) paused = !paused;
                else if (k == XK_r) load_scene(scene);
                else if (k == XK_t) trails = !trails;
                else if (k == XK_1 || k == XK_2 || k == XK_3) { scene = (int)(k - XK_0); load_scene(scene); }
                else if (k == XK_plus || k == XK_equal || k == XK_KP_Add) { if (substeps < 32) substeps *= 2; }
                else if (k == XK_minus || k == XK_KP_Subtract) { if (substeps > 1) substeps /= 2; }
                else if (k == XK_c) center_of_mass(&cam_x, &cam_y);
                else if (k == XK_p) want_shot = 1;
                break;
            }
            case ButtonPress:
                if (ev.xbutton.button == Button1) {
                    dragging = 1; last_mx = ev.xbutton.x; last_my = ev.xbutton.y;
                } else if (ev.xbutton.button == Button3) {
                    double wx, wy;
                    screen_to_world(ev.xbutton.x, ev.xbutton.y, &wx, &wy);
                    int i = add_body(wx, wy, 0, 0, 800.0);
                    if (i >= 0) compute_accel();
                } else if (ev.xbutton.button == Button4 || ev.xbutton.button == Button5) {
                    /* zoom around cursor */
                    double wx, wy, f = ev.xbutton.button == Button4 ? 0.85 : 1.0 / 0.85;
                    screen_to_world(ev.xbutton.x, ev.xbutton.y, &wx, &wy);
                    cam_zoom *= f;
                    cam_x = wx - (wx - cam_x) * f;
                    cam_y = wy - (wy - cam_y) * f;
                }
                break;
            case ButtonRelease:
                if (ev.xbutton.button == Button1) dragging = 0;
                break;
            case MotionNotify:
                if (dragging) {
                    cam_x -= (ev.xmotion.x - last_mx) * cam_zoom;
                    cam_y += (ev.xmotion.y - last_my) * cam_zoom;
                    last_mx = ev.xmotion.x; last_my = ev.xmotion.y;
                }
                break;
            }
        }

        if (!paused) {
            for (int s = 0; s < substeps; s++) step(dt);
            if (++frame % 2 == 0) record_trails();
        }

        render(fps);
        if (shot_path && frame >= shot_frames) {
            double cx, cy, px = 0, py = 0;
            center_of_mass(&cx, &cy);
            for (int i = 0; i < W.n; i++) { px += W.m[i] * W.vx[i]; py += W.m[i] * W.vy[i]; }
            printf("t=%.2f  COM=(%.3f, %.3f)  momentum=(%.4f, %.4f)  cam=(%.1f,%.1f) zoom=%.4f win=%dx%d\n",
                   sim_time, cx, cy, px, py, cam_x, cam_y, cam_zoom, win_w, win_h);
            save_ppm(shot_path); running = 0;
        }
        if (want_shot) { save_ppm("screenshot.ppm"); want_shot = 0; }
        glXSwapBuffers(dpy, win);

        fps_frames++;
        double t1 = now_sec();
        if (t1 - fps_t0 > 0.5) { fps = fps_frames / (t1 - fps_t0); fps_frames = 0; fps_t0 = t1; }

        /* cap at ~60 fps in case vsync is unavailable */
        double spare = 1.0 / 60.0 - (t1 - t0);
        if (spare > 0) {
            struct timespec ts = { 0, (long)(spare * 1e9) };
            nanosleep(&ts, NULL);
        }
    }

    if (font) XFreeFont(dpy, font);
    glXMakeCurrent(dpy, None, NULL);
    glXDestroyContext(dpy, ctx);
    XDestroyWindow(dpy, win);
    XFree(vi);
    XCloseDisplay(dpy);
    return 0;
}
