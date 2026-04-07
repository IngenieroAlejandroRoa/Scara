import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons

# PySerial
import serial
from serial.tools import list_ports
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# -------------------- Parámetros del robot (mm) --------------------
L1, L2, L3 = 59.95, 39.97, 19.96
z1 = 35.6
z2 = z1 + 7.75
z3 = z2 - 7.75  # vuelve a z1

# Offsets: en tu simulación 90° = "cero" (por eso restas 90)
ZERO1 = 90
ZERO2 = 90
ZERO3 = 90

# -------------------- Cuaterniones (numérico) --------------------
def quat_from_yaw(phi):
    # [w, x, y, z]
    return np.array([np.cos(phi / 2.0), 0.0, 0.0, np.sin(phi / 2.0)], dtype=float)

def quat_conj(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z], dtype=float)

def quat_mul(q1, q2):
    w1, x1, y1, z1_ = q1
    w2, x2, y2, z2_ = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1_*z2_,
        w1*x2 + x1*w2 + y1*z2_ - z1_*y2,
        w1*y2 - x1*z2_ + y1*w2 + z1_*x2,
        w1*z2_ + x1*y2 - y1*x2 + z1_*w2
    ], dtype=float)

def rotate_vec_by_quat(v, q):
    vq = np.array([0.0, v[0], v[1], v[2]], dtype=float)
    return quat_mul(quat_mul(q, vq), quat_conj(q))[1:]

# -------------------- Cinemática directa para puntos --------------------
def fk_points(t1, t2, t3):
    P0 = np.array([0.0, 0.0, z1])
    P1 = np.array([L1*np.cos(t1), L1*np.sin(t1), z1])
    P1u = np.array([P1[0], P1[1], z2])

    a12 = t1 + t2
    P2 = np.array([P1u[0] + L2*np.cos(a12), P1u[1] + L2*np.sin(a12), z2])
    P2d = np.array([P2[0], P2[1], z3])

    a123 = t1 + t2 + t3
    P3 = np.array([P2d[0] + L3*np.cos(a123), P2d[1] + L3*np.sin(a123), z3])

    return [P0, P1, P1u, P2, P2d, P3], a123

# -------------------- Serial helpers --------------------
def list_serial_ports():
    ports = list_ports.comports()
    if not ports:
        print("No veo puertos seriales. ¿Conectaste el ESP32?")
        return
    print("Puertos disponibles:")
    for p in ports:
        print(f" - {p.device} | {p.description}")

def open_serial(port, baud=115200):
    if not port:
        return None
    try:
        ser = serial.Serial(port, baudrate=baud, timeout=0.05)
        time.sleep(2.0)  # ESP32 suele resetear al abrir el puerto
        ser.reset_input_buffer()
        print(f"[OK] Conectado a {port} @ {baud}")
        return ser
    except Exception as e:
        print(f"[WARN] No pude abrir el puerto {port}: {e}")
        return None

def send_angles(ser, a1, a2, a3):
    if ser is None:
        return
    msg = f"{int(a1)} {int(a2)} {int(a3)}\n"
    try:
        ser.write(msg.encode("ascii"))
        # leer respuestas si las hay
        time.sleep(0.02)
        while ser.in_waiting:
            line = ser.readline().decode(errors="ignore").strip()
            if line:
                print(f"[ESP32] {line}")
    except Exception as e:
        print(f"[WARN] Error enviando por serial: {e}")

# -------------------- Plot + UI --------------------
def main():
    # === CONFIG SERIAL (CAMBIA ESTO) ===
    # Windows: "COM3" (ejemplo)
    # Linux: "/dev/ttyUSB0" o "/dev/ttyACM0"
    # Mac: "/dev/tty.SLAB_USBtoUART" (ejemplo)
    PORT = "/dev/ttyUSB0"
    BAUD = 115200

    list_serial_ports()
    ser = open_serial(PORT, BAUD)

    # Estado de auto-envío + throttling
    state = {
        "auto_send": False,
        "last_send_t": 0.0
    }

    # Figura 3D
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection='3d')
    plt.subplots_adjust(left=0.08, bottom=0.28)

    reach = L1 + L2 + L3

    def draw(theta1_deg, theta2_deg, theta3_deg, do_send=False):
        # Conversión a radianes con offset (90° = 0)
        t1 = np.deg2rad(theta1_deg - ZERO1)
        t2 = np.deg2rad(theta2_deg - ZERO2)
        t3 = np.deg2rad(theta3_deg - ZERO3)

        pts, phi = fk_points(t1, t2, t3)
        P3 = pts[-1]

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        zs = [p[2] for p in pts]

        q = quat_from_yaw(phi)

        # Orientación (flecha) en XY usando cuaternión
        v0 = np.array([1.0, 0.0, 0.0], dtype=float)
        v_rot = rotate_vec_by_quat(v0, q)
        arrow_len = 12.0
        P3_tip = P3 + arrow_len * np.array([v_rot[0], v_rot[1], 0.0])

        ax.cla()
        ax.set_xlim(-reach, reach)
        ax.set_ylim(-reach, reach)
        ax.set_zlim(0, max(60, z2 + 10))
        ax.view_init(elev=60, azim=260)

        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("Z (mm)")

        ax.set_title(
            f"RRR SCARA horizontal | θ1={int(theta1_deg)}°, θ2={int(theta2_deg)}°, θ3={int(theta3_deg)}°\n"
            f"Punta (X,Y,Z) = ({P3[0]:.2f}, {P3[1]:.2f}, {P3[2]:.2f}) mm | "
            f"q=[{q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}, {q[3]:.3f}]"
        )

        # Robot + flecha orientación
        ax.plot(xs, ys, zs, lw=3, marker='o')
        ax.plot([P3[0], P3_tip[0]], [P3[1], P3_tip[1]], [P3[2], P3_tip[2]], lw=2)

        fig.canvas.draw_idle()

        print(f"Punta: X={P3[0]:.2f} mm, Y={P3[1]:.2f} mm, Z={P3[2]:.2f} mm")

        if do_send:
            send_angles(ser, theta1_deg, theta2_deg, theta3_deg)

    # Sliders
    ax_s1 = plt.axes([0.15, 0.19, 0.7, 0.03])
    ax_s2 = plt.axes([0.15, 0.14, 0.7, 0.03])
    ax_s3 = plt.axes([0.15, 0.09, 0.7, 0.03])

    s1 = Slider(ax_s1, "θ1 (°)", 0, 180, valinit=90, valstep=1)
    s2 = Slider(ax_s2, "θ2 (°)", 0, 180, valinit=90, valstep=1)
    s3 = Slider(ax_s3, "θ3 (°)", 0, 180, valinit=90, valstep=1)

    # Check auto send
    ax_chk = plt.axes([0.15, 0.02, 0.18, 0.06])
    chk = CheckButtons(ax_chk, ["Auto Serial"], [False])

    def on_check(label):
        state["auto_send"] = not state["auto_send"]
        print(f"Auto Serial = {state['auto_send']}")

    chk.on_clicked(on_check)

    # Botón enviar
    ax_btn_send = plt.axes([0.38, 0.02, 0.18, 0.06])
    btn_send = Button(ax_btn_send, "Enviar ahora")

    def on_send(event):
        draw(s1.val, s2.val, s3.val, do_send=True)

    btn_send.on_clicked(on_send)

    # Botón reset
    ax_btn_reset = plt.axes([0.60, 0.02, 0.18, 0.06])
    btn_reset = Button(ax_btn_reset, "Reset 90-90-90")

    def on_reset(event):
        s1.set_val(90)
        s2.set_val(90)
        s3.set_val(90)
        draw(90, 90, 90, do_send=True)

    btn_reset.on_clicked(on_reset)

    # Update al mover sliders (con throttling para serial)
    def on_slider_change(val):
        now = time.time()
        draw(s1.val, s2.val, s3.val, do_send=False)

        if state["auto_send"]:
            # throttling (evita spamear el ESP32)
            if (now - state["last_send_t"]) > 0.25:
                state["last_send_t"] = now
                send_angles(ser, s1.val, s2.val, s3.val)

    s1.on_changed(on_slider_change)
    s2.on_changed(on_slider_change)
    s3.on_changed(on_slider_change)

    # Dibujo inicial
    draw(90, 90, 90, do_send=False)

    # Cierre limpio
    def on_close(event):
        if ser is not None:
            try:
                ser.close()
                print("[OK] Serial cerrado.")
            except:
                pass

    fig.canvas.mpl_connect("close_event", on_close)

    plt.show()

if __name__ == "__main__":
    main()

