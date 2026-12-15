# gravity-sim

2D N-body gravity simulation in C, visualized with OpenGL (Xlib + GLX, no extra libraries).

## Build & run

    make          # build -> build/gravity-sim
    make run      # build and run
    ./build/gravity-sim --scene 2                  # start on a specific scene
    ./build/gravity-sim --scene 1 --shot 300 out.ppm   # render 300 frames, save image, exit

Needs: gcc, make, libGL and libX11 headers (already present on this machine).

In VS Code: Ctrl+Shift+B builds; F5 builds a debug binary and runs it under gdb.

## Scenes
1. Spiral galaxy: 3000 stars orbiting a central black hole
2. Galaxy collision: two counter-rotating galaxies on a collision course
3. Binary star stirring a gas disk

## Controls
    1 / 2 / 3     switch scene
    Space         pause / resume
    R             reset scene
    T             toggle trails
    + / -         simulation speed (substeps per frame)
    Left drag     pan
    Mouse wheel   zoom (around cursor)
    Right click   drop a black hole
    C             center camera on center of mass
    P             save screenshot.ppm
    Esc / Q       quit

## How it works
- Direct O(N^2) force summation with Plummer softening, parallelized with OpenMP.
- Leapfrog (kick-drift-kick) integrator: symplectic, keeps orbits stable long-term.
- Stars are colored by speed (blue = slow, orange = fast), drawn with additive blending.

Tunables are at the top of src/main.c (G, softening, dt, MAX_BODIES, TRAIL_LEN).
