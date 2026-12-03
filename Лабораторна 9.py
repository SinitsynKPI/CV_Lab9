import sys
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

import glfw
from OpenGL.GL import *
from OpenGL.GLU import *

WIDTH, HEIGHT = 1280, 720
FPS = 30
OUT = Path("frames")
OUT.mkdir(exist_ok=True)

N_TOYS = 8
SPACING = 3.4
SPEED = 1.8

FORM_X = -10.5
ASM_X = -5.75
PAINT_X = -1.0
STAMP_X = 2.0
QC_X = 5.0
PACK_X = 10.0

REJECT_Z = 3.0
REJECT_X = QC_X + 1.9

COLORS = [
    (0.55, 0.32, 0.14), 
    (0.94, 0.90, 0.85), 
    (0.90, 0.40, 0.10),  
    (0.55, 0.57, 0.63),  
    (0.95, 0.72, 0.27),  
    (0.60, 0.40, 0.20),  
]


def clamp01(v):
    return max(0.0, min(1.0, v))


def lerp(a, b, u):
    return a + (b - a) * u


def smoothstep(edge0, edge1, x):
    if edge1 == edge0:
        return 1.0 if x >= edge1 else 0.0
    t = clamp01((x - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def draw_box(sx, sy, sz):
    verts = [
        (sx, sy, sz), (sx, sy, -sz), (sx, -sy, sz), (sx, -sy, -sz),
        (-sx, sy, sz), (-sx, sy, -sz), (-sx, -sy, sz), (-sx, -sy, -sz),
    ]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 2, 6, 4), (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6)]
    norms = [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0)]
    glBegin(GL_QUADS)
    for face, n in zip(faces, norms):
        glNormal3f(*n)
        for i in face:
            glVertex3f(*verts[i])
    glEnd()


def draw_sphere(r, slices=14, stacks=10):
    for i in range(stacks):
        lat0 = math.pi * (-0.5 + i / stacks)
        lat1 = math.pi * (-0.5 + (i + 1) / stacks)
        z0, z1 = math.sin(lat0), math.sin(lat1)
        r0, r1 = math.cos(lat0), math.cos(lat1)
        glBegin(GL_QUAD_STRIP)
        for j in range(slices + 1):
            lng = 2 * math.pi * j / slices
            x, y = math.cos(lng), math.sin(lng)
            glNormal3f(x * r0, y * r0, z0)
            glVertex3f(x * r0 * r, y * r0 * r, z0 * r)
            glNormal3f(x * r1, y * r1, z1)
            glVertex3f(x * r1 * r, y * r1 * r, z1 * r)
        glEnd()


def draw_ellipsoid(rx, ry, rz, slices=16, stacks=12):
    glPushMatrix()
    glScalef(rx, ry, rz)
    draw_sphere(1.0, slices=slices, stacks=stacks)
    glPopMatrix()


def draw_cylinder(r, h, slices=12):
    glBegin(GL_QUAD_STRIP)
    for i in range(slices + 1):
        a = 2 * math.pi * i / slices
        c, s = math.cos(a), math.sin(a)
        glNormal3f(c, 0, s)
        glVertex3f(c * r, -h / 2, s * r)
        glVertex3f(c * r, h / 2, s * r)
    glEnd()
    for sign in (-1, 1):
        glBegin(GL_TRIANGLE_FAN)
        glNormal3f(0, sign, 0)
        glVertex3f(0, sign * h / 2, 0)
        for i in range(slices + 1):
            a = 2 * math.pi * i / slices
            glVertex3f(math.cos(a) * r, sign * h / 2, math.sin(a) * r)
        glEnd()


def draw_cone(r, h, slices=12):
    glBegin(GL_TRIANGLES)
    for i in range(slices):
        a0 = 2 * math.pi * i / slices
        a1 = 2 * math.pi * (i + 1) / slices
        glNormal3f(math.cos((a0 + a1) / 2), 0.4, math.sin((a0 + a1) / 2))
        glVertex3f(math.cos(a0) * r, 0, math.sin(a0) * r)
        glVertex3f(math.cos(a1) * r, 0, math.sin(a1) * r)
        glVertex3f(0, h, 0)
    glEnd()


def stage_for_x(x):
    if x < -8.0:
        return 0
    if x < -3.5:
        return 1
    if x < 1.5:
        return 2
    if x < 6.5:
        return 3
    return 4


def is_defect(i):
    return (i % 5) == 4


def draw_eyes(s, y=0.98, z=0.25, dist=0.11, size=0.048, missing_left=False):
    glColor3f(0.98, 0.98, 0.98)
    for side in (-1, 1):
        if missing_left and side == -1:
            continue
        glPushMatrix()
        glTranslatef(side * dist * s, y * s, z * s)
        draw_ellipsoid(size * 1.15 * s, size * 1.25 * s, size * 0.95 * s, 12, 10)
        glPopMatrix()

    glColor3f(0.06, 0.05, 0.05)
    for side in (-1, 1):
        if missing_left and side == -1:
            continue
        glPushMatrix()
        glTranslatef(side * dist * s, y * s, (z + size * 0.65) * s)
        draw_ellipsoid(size * 0.75 * s, size * 0.85 * s, size * 0.6 * s, 10, 8)
        glPopMatrix()

    glColor3f(1.0, 1.0, 1.0)
    for side in (-1, 1):
        if missing_left and side == -1:
            continue
        glPushMatrix()
        glTranslatef(
            (side * dist + size * 0.25) * s,
            (y + size * 0.32) * s,
            (z + size * 1.15) * s,
        )
        draw_sphere(size * 0.25 * s, 8, 6)
        glPopMatrix()

    if missing_left:
        glColor3f(0.45, 0.14, 0.18)
        glPushMatrix()
        glTranslatef(-dist * s, y * s, (z + 0.01) * s)
        draw_ellipsoid(size * 1.05 * s, size * 1.05 * s, size * 0.35 * s, 10, 8)
        glPopMatrix()


def draw_muzzle_and_nose(s, y, z, muzzle_col, nose_col=(0.1, 0.06, 0.04), nose_r=0.045, z_shift=0.0):
    glColor3f(*muzzle_col)
    glPushMatrix()
    glTranslatef(0, (y - 0.04) * s, (z + z_shift) * s)
    draw_ellipsoid(0.12 * s, 0.09 * s, 0.10 * s, 12, 10)
    glPopMatrix()

    glColor3f(*nose_col)
    glPushMatrix()
    glTranslatef(0, (y - 0.01) * s, (z + 0.08 + z_shift) * s)
    draw_ellipsoid(nose_r * 1.15 * s, nose_r * 0.9 * s, nose_r * 0.9 * s, 10, 8)
    glPopMatrix()


def draw_paws_and_feet(s, body_c, pad_c):
    glColor3f(*body_c)
    for dx, dz, rx, ry, rz in [
        (-0.24, 0.22, 0.12, 0.10, 0.16),
        (0.24, 0.22, 0.12, 0.10, 0.16),
        (-0.23, -0.18, 0.12, 0.10, 0.15),
        (0.23, -0.18, 0.12, 0.10, 0.15),
    ]:
        glPushMatrix()
        glTranslatef(dx * s, 0.11 * s, dz * s)
        draw_ellipsoid(rx * s, ry * s, rz * s, 12, 10)
        glPopMatrix()

    glColor3f(*pad_c)
    for dx in (-0.24, 0.24):
        glPushMatrix()
        glTranslatef(dx * s, 0.12 * s, 0.36 * s)
        draw_ellipsoid(0.065 * s, 0.055 * s, 0.04 * s, 10, 8)
        glPopMatrix()


def draw_toy(species, s, stage, defect=False, x_pos=0.0):
    col = COLORS[species]
    white = (0.96, 0.96, 0.96)

    if stage == 0:
        glColor3f(*white)
        glPushMatrix()
        glTranslatef(0, 0.4 * s, 0)
        draw_sphere(0.42 * s, 14, 10)
        glPopMatrix()
        glColor3f(0.85, 0.85, 0.85)
        glPushMatrix()
        glTranslatef(0, 0.85 * s, 0)
        draw_cylinder(0.04 * s, 0.12 * s, 8)
        glPopMatrix()
        return

    if x_pos <= PAINT_X:
        body_c = white
    else:
        paint_u = smoothstep(PAINT_X, PAINT_X + 2.2, x_pos)
        body_c = tuple(lerp(b, a, paint_u) for a, b in zip(col, white))

    muzzle_c = tuple(min(1.0, c * 1.18 + 0.08) for c in body_c) if x_pos > PAINT_X else (0.99, 0.99, 0.99)
    pad_c = (0.82, 0.56, 0.52) if x_pos > PAINT_X else (0.88, 0.88, 0.88)

    glColor3f(*body_c)
    glPushMatrix()
    glTranslatef(0, 0.40 * s, 0)
    if species == 3:
        draw_ellipsoid(0.46 * s, 0.42 * s, 0.44 * s, 16, 12)
    else:
        draw_ellipsoid(0.39 * s, 0.43 * s, 0.37 * s, 16, 12)
    glPopMatrix()

    if stage < 1:
        return

    glColor3f(*body_c)
    glPushMatrix()
    glTranslatef(0, 0.72 * s, 0.02 * s)
    draw_ellipsoid(0.22 * s, 0.11 * s, 0.20 * s, 12, 8)
    glPopMatrix()

    glPushMatrix()
    glTranslatef(0, 0.96 * s, 0.05 * s)
    draw_ellipsoid(0.30 * s, 0.28 * s, 0.28 * s, 16, 12)
    glPopMatrix()

    if species == 0:
        for side in (-1, 1):
            glColor3f(*body_c)
            glPushMatrix()
            glTranslatef(side * 0.25 * s, 1.19 * s, 0.02 * s)
            draw_ellipsoid(0.12 * s, 0.12 * s, 0.09 * s, 12, 10)
            glPopMatrix()
            if stage >= 3:
                glColor3f(*pad_c)
                glPushMatrix()
                glTranslatef(side * 0.25 * s, 1.19 * s, 0.08 * s)
                draw_ellipsoid(0.065 * s, 0.065 * s, 0.035 * s, 10, 8)
                glPopMatrix()
        glColor3f(*body_c)
        glPushMatrix()
        glTranslatef(0, 0.34 * s, -0.39 * s)
        draw_sphere(0.085 * s, 10, 8)
        glPopMatrix()

    elif species == 1:
        for side in (-1, 1):
            glColor3f(*body_c)
            glPushMatrix()
            glTranslatef(side * 0.12 * s, 1.33 * s, -0.02 * s)
            glRotatef(side * 12, 0, 0, 1)
            glRotatef(-14, 1, 0, 0)
            draw_ellipsoid(0.075 * s, 0.25 * s, 0.05 * s, 12, 10)
            glPopMatrix()
            if stage >= 3:
                glColor3f(0.95, 0.62, 0.70)
                glPushMatrix()
                glTranslatef(side * 0.12 * s, 1.32 * s, 0.02 * s)
                glRotatef(side * 12, 0, 0, 1)
                glRotatef(-14, 1, 0, 0)
                draw_ellipsoid(0.042 * s, 0.19 * s, 0.025 * s, 10, 8)
                glPopMatrix()
        glColor3f(0.98, 0.97, 0.96)
        glPushMatrix()
        glTranslatef(0, 0.34 * s, -0.40 * s)
        draw_sphere(0.10 * s, 12, 10)
        glPopMatrix()

    elif species == 2:
        for side in (-1, 1):
            glColor3f(*body_c)
            glPushMatrix()
            glTranslatef(side * 0.18 * s, 1.14 * s, 0.02 * s)
            glRotatef(side * 22, 0, 0, 1)
            draw_cone(0.11 * s, 0.24 * s, 12)
            glPopMatrix()
        glColor3f(*body_c)
        glPushMatrix()
        glTranslatef(0, 0.38 * s, -0.48 * s)
        glRotatef(-35, 1, 0, 0)
        draw_ellipsoid(0.13 * s, 0.13 * s, 0.24 * s, 14, 10)
        glTranslatef(0, 0.02 * s, -0.18 * s)
        glColor3f(0.97, 0.95, 0.92)
        draw_ellipsoid(0.10 * s, 0.10 * s, 0.12 * s, 12, 10)
        glPopMatrix()

    elif species == 3:
        glColor3f(*body_c)
        glPushMatrix()
        glTranslatef(0, 0.84 * s, 0.33 * s)
        glRotatef(26, 1, 0, 0)
        draw_cylinder(0.075 * s, 0.24 * s, 12)
        glTranslatef(0, -0.14 * s, 0.05 * s)
        glRotatef(28, 1, 0, 0)
        draw_cylinder(0.055 * s, 0.20 * s, 10)
        glPopMatrix()

        for side in (-1, 1):
            glColor3f(*body_c)
            glPushMatrix()
            glTranslatef(side * 0.34 * s, 0.99 * s, 0.02 * s)
            glRotatef(side * 32, 0, 1, 0)
            draw_ellipsoid(0.18 * s, 0.24 * s, 0.05 * s, 14, 10)
            glPopMatrix()

        glPushMatrix()
        glTranslatef(0, 0.42 * s, -0.46 * s)
        glRotatef(-35, 1, 0, 0)
        draw_cylinder(0.025 * s, 0.24 * s, 8)
        glPopMatrix()

    elif species == 4:
        for side in (-1, 1):
            glColor3f(*body_c)
            glPushMatrix()
            glTranslatef(side * 0.17 * s, 1.13 * s, 0.02 * s)
            glRotatef(side * 18, 0, 0, 1)
            draw_cone(0.10 * s, 0.20 * s, 12)
            glPopMatrix()
        glColor3f(*body_c)
        glPushMatrix()
        glTranslatef(0.05 * s, 0.38 * s, -0.44 * s)
        glRotatef(-48, 1, 0, 0)
        draw_cylinder(0.045 * s, 0.42 * s, 10)
        glPopMatrix()

    else:
        for side in (-1, 1):
            glColor3f(*pad_c if x_pos > PAINT_X else body_c)
            glPushMatrix()
            glTranslatef(side * 0.27 * s, 0.93 * s, 0.05 * s)
            glRotatef(side * 14, 0, 0, 1)
            glRotatef(18, 1, 0, 0)
            draw_ellipsoid(0.08 * s, 0.18 * s, 0.05 * s, 12, 10)
            glPopMatrix()
        glColor3f(*body_c)
        glPushMatrix()
        glTranslatef(0, 0.44 * s, -0.42 * s)
        glRotatef(-42, 1, 0, 0)
        draw_cylinder(0.045 * s, 0.26 * s, 10)
        glPopMatrix()

    draw_paws_and_feet(s, body_c, pad_c)

    if stage >= 3:
        draw_eyes(
            s,
            y=1.00 if species != 3 else 1.04,
            z=0.27,
            dist=0.11,
            missing_left=defect,
        )
        if species == 0:
            draw_muzzle_and_nose(s, 0.91, 0.28, muzzle_c, nose_r=0.048)
        elif species == 1:
            draw_muzzle_and_nose(s, 0.90, 0.28, muzzle_c, nose_col=(0.92, 0.46, 0.52), nose_r=0.038)
        elif species == 2:
            draw_muzzle_and_nose(s, 0.90, 0.29, white if x_pos > PAINT_X else muzzle_c, nose_r=0.045)
        elif species == 4:
            draw_muzzle_and_nose(s, 0.89, 0.28, muzzle_c, nose_col=(0.92, 0.50, 0.56), nose_r=0.036)
        elif species == 5:
            draw_muzzle_and_nose(s, 0.90, 0.29, muzzle_c, nose_r=0.048)


def draw_floor():
    glColor3f(0.42, 0.44, 0.48)
    glBegin(GL_QUADS)
    glNormal3f(0, 1, 0)
    glVertex3f(-16, -1.5, -8)
    glVertex3f(16, -1.5, -8)
    glVertex3f(16, -1.5, 8)
    glVertex3f(-16, -1.5, 8)
    glEnd()


def draw_walls():
    glColor3f(0.78, 0.72, 0.62)
    glBegin(GL_QUADS)
    glNormal3f(0, 0, 1)
    glVertex3f(-16, -1.5, -7.8)
    glVertex3f(16, -1.5, -7.8)
    glVertex3f(16, 6.0, -7.8)
    glVertex3f(-16, 6.0, -7.8)
    glEnd()
    glColor3f(0.74, 0.68, 0.58)
    for x, n in ((-15.5, 1), (15.5, -1)):
        glBegin(GL_QUADS)
        glNormal3f(n, 0, 0)
        glVertex3f(x, -1.5, -7.8)
        glVertex3f(x, -1.5, 7)
        glVertex3f(x, 6.0, 7)
        glVertex3f(x, 6.0, -7.8)
        glEnd()


def draw_conveyor(t):
    glColor3f(0.16, 0.16, 0.18)
    glBegin(GL_QUADS)
    glNormal3f(0, 1, 0)
    glVertex3f(-14, 0, -1.5)
    glVertex3f(14, 0, -1.5)
    glVertex3f(14, 0, 1.5)
    glVertex3f(-14, 0, 1.5)
    glEnd()
    glColor3f(0.28, 0.28, 0.30)
    off = (t * SPEED) % 1.5
    for i in range(-12, 13):
        x0 = i * 1.5 + off
        glBegin(GL_QUADS)
        glNormal3f(0, 1, 0)
        glVertex3f(x0, 0.015, -1.35)
        glVertex3f(x0 + 0.4, 0.015, -1.35)
        glVertex3f(x0 + 0.4, 0.015, 1.35)
        glVertex3f(x0, 0.015, 1.35)
        glEnd()
    glColor3f(0.35, 0.38, 0.42)
    for z in (-1.65, 1.65):
        glBegin(GL_QUADS)
        glVertex3f(-14, 0, z)
        glVertex3f(14, 0, z)
        glVertex3f(14, 0.35, z)
        glVertex3f(-14, 0.35, z)
        glEnd()
    glColor3f(0.12, 0.12, 0.14)
    for x in np.arange(-13, 14, 2.5):
        glPushMatrix()
        glTranslatef(x, -0.22, 0)
        glRotatef(90, 1, 0, 0)
        draw_cylinder(0.15, 2.6, 10)
        glPopMatrix()
    glColor3f(0.22, 0.22, 0.25)
    for x in (-12, -6, 0, 6, 12):
        for z in (-1.95, 1.95):
            glPushMatrix()
            glTranslatef(x, -0.85, z)
            draw_box(0.1, 0.85, 0.1)
            glPopMatrix()


def draw_forming_station(t, active):
    x = FORM_X
    glColor3f(0.45, 0.28, 0.15)
    for z in (-2.05, 2.05):
        glPushMatrix()
        glTranslatef(x, 1.4, z)
        draw_box(0.16, 1.4, 0.16)
        glPopMatrix()
    glPushMatrix()
    glTranslatef(x, 2.75, 0)
    draw_box(0.18, 0.14, 2.15)
    glPopMatrix()

    press_y = lerp(2.15, 1.55, 0.5 + 0.5 * math.sin(t * 4.5)) if active else 2.20
    glColor3f(0.65, 0.38, 0.20)
    glPushMatrix()
    glTranslatef(x, press_y, 0)
    draw_cylinder(0.26, 0.22, 14)
    glPopMatrix()


def draw_side_machine(x, col, arm_ang=0):
    glColor3f(*col)
    glPushMatrix()
    glTranslatef(x, 0.7, 3.2)
    draw_box(0.85, 0.7, 0.65)
    glPopMatrix()
    glColor3f(0.2, 0.55, 0.75)
    glPushMatrix()
    glTranslatef(x, 1.05, 3.85)
    draw_box(0.35, 0.22, 0.02)
    glPopMatrix()
    glColor3f(0.4, 0.4, 0.44)
    glPushMatrix()
    glTranslatef(x, 1.5, 3.2)
    glRotatef(arm_ang, 0, 1, 0)
    draw_box(0.09, 0.09, 0.85)
    glTranslatef(0, 0, 0.85)
    glColor3f(0.7, 0.3, 0.2)
    draw_box(0.16, 0.07, 0.16)
    glPopMatrix()


def draw_paint_station(t, active):
    x = PAINT_X
    glColor3f(0.45, 0.32, 0.16)
    for z in (-2.1, 2.1):
        glPushMatrix()
        glTranslatef(x, 1.4, z)
        draw_box(0.18, 1.4, 0.18)
        glPopMatrix()
    glColor3f(0.40, 0.30, 0.15)
    glPushMatrix()
    glTranslatef(x, 2.75, 0)
    draw_box(0.2, 0.15, 2.2)
    glPopMatrix()
    for i, c in enumerate([(0.9, 0.25, 0.15), (0.25, 0.55, 0.9), (0.95, 0.8, 0.2)]):
        glColor3f(*c)
        glPushMatrix()
        glTranslatef(x - 0.45 + i * 0.45, 3.15, 0)
        draw_cylinder(0.14, 0.4, 12)
        glPopMatrix()
    glColor3f(0.25, 0.25, 0.28)
    glPushMatrix()
    glTranslatef(x, 2.4, 0)
    glRotatef(180, 1, 0, 0)
    draw_cone(0.14, 0.4, 12)
    glPopMatrix()
    glColor3f(0.35, 0.35, 0.38)
    glPushMatrix()
    glTranslatef(x, 0.05, 0)
    draw_box(0.9, 0.04, 1.4)
    glPopMatrix()
    if active:
        glDisable(GL_LIGHTING)
        for k in range(20):
            u = (k / 20.0 + t * 3.0) % 1.0
            px = x + 0.12 * math.sin(k * 4.2 + t * 6)
            py = 2.35 - u * 1.6
            pz = 0.10 * math.cos(k * 3.5 + t * 4)
            glColor4f(0.95, 0.55, 0.2, 0.75 * (1 - u))
            glPushMatrix()
            glTranslatef(px, py, pz)
            draw_sphere(0.035 + 0.05 * u, 6, 5)
            glPopMatrix()
        glEnable(GL_LIGHTING)


def draw_face_stamp_station(stamp_down_factor):
    x = STAMP_X
    glColor3f(0.25, 0.35, 0.48)
    for z in (-2.1, 2.1):
        glPushMatrix()
        glTranslatef(x, 1.5, z)
        draw_box(0.16, 1.5, 0.16)
        glPopMatrix()
    glColor3f(0.22, 0.32, 0.45)
    glPushMatrix()
    glTranslatef(x, 2.95, 0)
    draw_box(0.18, 0.14, 2.2)
    glPopMatrix()

    top_y = 2.48
    bot_y = 2.08
    u = smoothstep(0.0, 1.0, stamp_down_factor)
    stamp_y = lerp(top_y, bot_y, u)

    rod_h = max(0.1, 2.92 - stamp_y)
    glColor3f(0.3, 0.3, 0.34)
    glPushMatrix()
    glTranslatef(x, 2.92 - rod_h * 0.5, 0)
    draw_cylinder(0.09, rod_h, 12)
    glPopMatrix()

    glColor3f(0.75, 0.22, 0.18)
    glPushMatrix()
    glTranslatef(x, stamp_y, 0)
    draw_box(0.55, 0.14, 0.55)
    glPopMatrix()

    glColor3f(0.12, 0.1, 0.08)
    for dx in (-0.14, 0.14):
        glPushMatrix()
        glTranslatef(x + dx, stamp_y - 0.16, 0.12)
        draw_sphere(0.06, 8, 6)
        glPopMatrix()
    glPushMatrix()
    glTranslatef(x, stamp_y - 0.17, 0.20)
    draw_sphere(0.048, 8, 6)
    glPopMatrix()


def draw_qc_station(t, defect_under, box_open_factor):
    x = QC_X
    glColor3f(0.18, 0.42, 0.28)
    for z in (-2.0, 2.0):
        glPushMatrix()
        glTranslatef(x, 1.5, z)
        draw_box(0.14, 1.5, 0.14)
        glPopMatrix()
    glPushMatrix()
    glTranslatef(x, 3.0, 0)
    draw_box(0.14, 0.12, 2.1)
    glPopMatrix()

    glDisable(GL_LIGHTING)
    glColor3f(1.0, 0.15, 0.15) if defect_under else glColor3f(0.3, 1.0, 0.4)
    sy = 1.0 + 0.6 * math.sin(t * 5)
    glPushMatrix()
    glTranslatef(x, sy, 0)
    draw_box(0.02, 0.02, 1.5)
    glPopMatrix()

    glColor3f(*( (1.0, 0.10, 0.08) if defect_under else (0.12, 0.95, 0.25) ))
    glPushMatrix()
    glTranslatef(x, 3.38, 0.12)
    draw_box(0.42, 0.18, 0.04)
    glPopMatrix()
    glEnable(GL_LIGHTING)

    glColor3f(0.18, 0.18, 0.2)
    glPushMatrix()
    glTranslatef(x + 0.7, 3.35, 0)
    draw_box(0.22, 0.5, 0.18)
    glPopMatrix()

    glColor3f(*( (0.08, 0.22, 0.1) if defect_under else (0.15, 1.0, 0.25) ))
    glPushMatrix()
    glTranslatef(x + 0.7, 3.5, 0.2)
    draw_sphere(0.13, 10, 8)
    glPopMatrix()

    glColor3f(*( (1.0, 0.12, 0.1) if defect_under else (0.28, 0.08, 0.08) ))
    glPushMatrix()
    glTranslatef(x + 0.7, 3.2, 0.2)
    draw_sphere(0.13, 10, 8)
    glPopMatrix()

    bx, by, bz = REJECT_X, 0.45, REJECT_Z
    bsx, bsy, bsz = 0.85, 0.45, 0.75
    wall_t = 0.06

    glColor3f(0.65, 0.15, 0.15)
    glPushMatrix()
    glTranslatef(bx, by - bsy + wall_t * 0.5, bz)
    draw_box(bsx, wall_t * 0.5, bsz)
    glPopMatrix()
    for sz_sign in (-1, 1):
        glPushMatrix()
        glTranslatef(bx, by, bz + sz_sign * (bsz - wall_t * 0.5))
        draw_box(bsx, bsy, wall_t * 0.5)
        glPopMatrix()
    for sx_sign in (-1, 1):
        glPushMatrix()
        glTranslatef(bx + sx_sign * (bsx - wall_t * 0.5), by, bz)
        draw_box(wall_t * 0.5, bsy, bsz)
        glPopMatrix()

    slide_u = smoothstep(0.0, 1.0, box_open_factor)
    slide_offset = lerp(0.0, 0.78, slide_u)
    half_w = bsx * 0.5

    glColor3f(0.82, 0.22, 0.20)
    glPushMatrix()
    glTranslatef(bx - half_w - slide_offset, by + bsy + 0.03, bz)
    draw_box(half_w, 0.03, bsz)
    glPopMatrix()
    glPushMatrix()
    glTranslatef(bx + half_w + slide_offset, by + bsy + 0.03, bz)
    draw_box(half_w, 0.03, bsz)
    glPopMatrix()


def draw_stage_plates():
    plates = [
        (FORM_X, (0.45, 0.28, 0.15)),
        (ASM_X, (0.20, 0.35, 0.50)),
        (PAINT_X, (0.50, 0.32, 0.10)),
        (STAMP_X, (0.18, 0.42, 0.25)),
        (PACK_X, (0.38, 0.22, 0.45)),
    ]
    for x, c in plates:
        glColor3f(*c)
        glPushMatrix()
        glTranslatef(x, 3.6, -1.85)
        draw_box(1.7, 0.4, 0.04)
        glPopMatrix()
        glColor3f(0.95, 0.85, 0.3)
        glPushMatrix()
        glTranslatef(x, 3.6, -1.8)
        draw_box(1.5, 0.28, 0.02)
        glPopMatrix()


def draw_pack_station():
    glColor3f(0.45, 0.35, 0.22)
    for z in (-3.3, 3.3):
        glPushMatrix()
        glTranslatef(11.2, 0.35, z)
        draw_box(1.5, 0.08, 0.95)
        glPopMatrix()
        for i, dx in enumerate([-0.55, 0.1, 0.75]):
            glColor3f(0.7 + i * 0.03, 0.52, 0.3)
            glPushMatrix()
            glTranslatef(11.2 + dx, 0.8, z)
            draw_box(0.4, 0.32, 0.38)
            glPopMatrix()


def draw_ceiling_lights():
    for x in (-10, -5, 0, 5, 10):
        glColor3f(0.3, 0.3, 0.32)
        glPushMatrix()
        glTranslatef(x, 4.9, 0.3)
        draw_cylinder(0.06, 0.45, 8)
        glTranslatef(0, -0.32, 0)
        glColor3f(0.98, 0.94, 0.75)
        draw_sphere(0.22, 10, 8)
        glPopMatrix()


def draw_factory(t, form_on, paint_on, stamp_factor, defect_under, box_open_factor):
    draw_walls()
    draw_floor()
    draw_conveyor(t)
    draw_stage_plates()

    draw_forming_station(t, form_on)
    draw_side_machine(ASM_X, (0.28, 0.38, 0.48), 18 * math.sin(t * 1.3))
    draw_side_machine(PACK_X, (0.40, 0.28, 0.45), 20 * math.sin(t * 1.0))

    draw_paint_station(t, paint_on)
    draw_face_stamp_station(stamp_factor)
    draw_qc_station(t, defect_under, box_open_factor)

    draw_pack_station()
    draw_ceiling_lights()

    glColor3f(0.15, 0.3, 0.5)
    glPushMatrix()
    glTranslatef(0, 5.3, -7.3)
    draw_box(5.0, 0.55, 0.05)
    glPopMatrix()
    glColor3f(0.95, 0.85, 0.3)
    glPushMatrix()
    glTranslatef(0, 5.3, -7.25)
    draw_box(4.6, 0.4, 0.03)
    glPopMatrix()


def init_gl():
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_LIGHT1)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glEnable(GL_NORMALIZE)
    glShadeModel(GL_SMOOTH)
    glClearColor(0.70, 0.66, 0.58, 1.0)
    glLightfv(GL_LIGHT0, GL_POSITION, (5, 12, 8, 1))
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.9, 0.88, 0.82, 1))
    glLightfv(GL_LIGHT0, GL_AMBIENT, (0.35, 0.35, 0.38, 1))
    glLightfv(GL_LIGHT1, GL_POSITION, (-6, 6, 4, 1))
    glLightfv(GL_LIGHT1, GL_DIFFUSE, (0.3, 0.32, 0.4, 1))
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(38, WIDTH / float(HEIGHT), 0.3, 80)
    glMatrixMode(GL_MODELVIEW)


def get_toys(t):
    toys = []
    for i in range(N_TOYS):
        x = -12.5 + i * SPACING + t * SPEED
        period = N_TOYS * SPACING
        x = ((x + 14) % period) - 14
        toys.append(dict(
            i=i, x=x, stage=stage_for_x(x),
            species=i % 6, defect=is_defect(i)
        ))
    return toys


def render(t):
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()
    gluLookAt(0.5, 7.5, 15.5, 0.5, 0.9, 0, 0, 1, 0)

    toys = get_toys(t)
    form_on = any(abs(tw["x"] - FORM_X) < 1.1 for tw in toys)
    paint_on = any(abs(tw["x"] - PAINT_X) < 1.1 for tw in toys)

    stamp_factor = 0.0
    for tw in toys:
        dist_s = abs(tw["x"] - STAMP_X)
        if dist_s < 1.2:
            stamp_factor = max(stamp_factor, smoothstep(1.2, 0.15, dist_s))

    defect_under = any(tw["defect"] and abs(tw["x"] - QC_X) < 1.2 for tw in toys)

    box_open_factor = 0.0
    for tw in toys:
        if tw["defect"] and tw["stage"] >= 3 and tw["x"] > QC_X:
            raw_prog = (tw["x"] - QC_X) / 2.2
            if 0.0 < raw_prog < 1.0:
                open_in = smoothstep(0.0, 0.18, raw_prog)
                close_out = 1.0 - smoothstep(0.85, 1.0, raw_prog)
                box_open_factor = max(box_open_factor, open_in * close_out)

    draw_factory(t, form_on, paint_on, stamp_factor, defect_under, box_open_factor)

    for tw in toys:
        x, stage, species, defect = tw["x"], tw["stage"], tw["species"], tw["defect"]
        y, z = 0.55, 0.15 * math.sin(tw["i"] * 1.7)
        sc = 0.95 + 0.05 * math.sin(tw["i"] * 2.1)

        if defect and stage >= 3 and x > QC_X:
            prog = clamp01((x - QC_X) / 2.2)
            move_u = smoothstep(0.0, 0.68, prog)
            drop_u = smoothstep(0.68, 1.0, prog)

            x = lerp(QC_X, REJECT_X, move_u)
            z = lerp(z, REJECT_Z, move_u)

            peak_y = 1.65
            if prog < 0.68:
                y = lerp(0.55, peak_y, smoothstep(0.0, 0.68, prog))
            else:
                y = lerp(peak_y, 0.12, drop_u)

            if prog >= 0.98:
                continue

        glPushMatrix()
        glTranslatef(x, y, z)
        glRotatef(4 * math.sin(tw["i"] * 1.3 + t * 0.5), 0, 1, 0)
        draw_toy(species, sc, stage, defect=defect and stage >= 3, x_pos=x)
        glPopMatrix()


def save_frame(path):
    data = glReadPixels(0, 0, WIDTH, HEIGHT, GL_RGB, GL_UNSIGNED_BYTE)
    img = Image.frombytes("RGB", (WIDTH, HEIGHT), data)
    img = img.transpose(Image.FLIP_TOP_BOTTOM)
    img.save(path)
    print(f"Збережено {path}")


def main():
    if not glfw.init():
        print("glfw init failed")
        sys.exit(1)

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 2)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
    window = glfw.create_window(WIDTH, HEIGHT, "Конвеєр іграшок", None, None)
    if not window:
        glfw.terminate()
        sys.exit(1)

    glfw.make_context_current(window)
    init_gl()

    t = 0.0
    paused = False
    frame_id = 0
    last = glfw.get_time()
    space_was = s_was = False

    print("=" * 58)
    print("  ESC/Q вихід | SPACE пауза | S зберегти кадр")
    print("=" * 58)

    while not glfw.window_should_close(window):
        now = glfw.get_time()
        dt = now - last
        last = now
        glfw.poll_events()

        if glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS or \
           glfw.get_key(window, glfw.KEY_Q) == glfw.PRESS:
            break

        space = glfw.get_key(window, glfw.KEY_SPACE) == glfw.PRESS
        if space and not space_was:
            paused = not paused
        space_was = space

        s_key = glfw.get_key(window, glfw.KEY_S) == glfw.PRESS
        if s_key and not s_was:
            save_frame(OUT / f"frame_{frame_id:04d}.png")
            frame_id += 1
        s_was = s_key

        if not paused:
            t += dt

        render(t)
        glfw.swap_buffers(window)

        elapsed = glfw.get_time() - now
        if elapsed < 1.0 / FPS:
            time.sleep(1.0 / FPS - elapsed)

    glfw.terminate()
    print("Готово.")


if __name__ == "__main__":
    main()
