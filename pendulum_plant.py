import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.animation as mplanimation
try:
    from pycloudpendulum import Client
except:
    from cloud_pendulum_local import Client
import os
import ast
import time
from misc import download_video
from animation_player import PendulumAnimation
from IPython.display import Video

class PendulumPlant:
    def __init__(self, mass=1.0, length=0.5, damping=0.1, gravity=9.81, inertia=None, torque_limit=np.inf):
        self.m = mass
        self.l = length
        self.b = damping
        self.g = gravity
        if inertia is None:
            self.I = mass*length*length
        else:
            self.I = inertia
        self.torque_limit = torque_limit

        self.dof = 1
        self.x = np.zeros(2*self.dof) #position, velocity
        self.t = 0.0 #time

        self.t_values = []
        self.x_values = []
        self.tau_values = []

    def set_state(self, time, x):
        self.x = x
        self.t = time

    def get_state(self):
        return self.t, self.x

    def forward_kinematics(self, pos):
        """
        forward kinematics, origin at fixed point
        """
        ee_pos_x = self.l * np.sin(pos)
        ee_pos_y = -self.l*np.cos(pos)
        return [ee_pos_x, ee_pos_y]

    def forward_dynamics(self, pos, vel, tau):
        """
        return acceleration from current position, velocity and torque.
        use self.m, self.g, self.l, self.b and self.I if needed
        """
        torque = np.clip(tau, -self.torque_limit, self.torque_limit)

        accn = (torque - self.m*self.g*self.l*np.sin(pos) - self.b*vel) / self.I

        #print(torque)

        return accn

    def inverse_dynamics(self, pos, vel, accn):
        """
        return torque acting on the revolute joint (tau) in terms of inputs
        use self.m, self.g, self.l, self.b and self.I if needed
        """
        tau_id = accn*self.I + self.m*self.g*self.l*np.sin(pos) + self.b*vel

        return tau_id

    def rhs(self, t, x, tau):

        """
        Computes the integrand of the equations of motion.
        """
        accn = self.forward_dynamics(x[0], x[1], tau)
        integ = np.array([x[1], accn])
        return integ

    def euler_integrator(self, t, y, dt, tau):
        """
        Implement Forward Euler Integration for a time-step dt and state y
        y = [pos, vel]
        """
        integ = self.rhs(t, y, tau)
        y_new = y + dt*integ
        return y_new

    def runge_integrator(self, t, y, dt, tau):
        """
        Bonus: Implement a fourth order Runge-Kutta Integration scheme
        """
        k1 = self.rhs(t, y, tau)
        k2 = self.rhs(t + 0.5*dt, y + 0.5*dt*k1, tau)
        k3 = self.rhs(t + 0.5*dt, y + 0.5*dt*k2, tau)
        k4 = self.rhs(t + dt, y + dt*k3, tau)
        integ = (k1 + 2*(k2 + k3) + k4) / 6.0

        y_new = y + dt*integ

        return y_new

    def step(self, tau, dt, integrator="euler"):
        tau = np.clip(tau, -self.torque_limit, self.torque_limit)
        if integrator == "runge_kutta":
            self.x = self.runge_integrator(self.t, self.x, dt, tau)
        elif integrator == "euler":
            self.x = self.euler_integrator(self.t, self.x, dt, tau)
        self.t += dt
        # Store the time series output
        self.t_values.append(self.t)
        self.x_values.append(self.x.copy())
        self.tau_values.append(tau)

    def simulate(self, t0, y0, tf, dt, controller=None, integrator="euler"):
        self.set_state(t0, y0)

        self.t_values = []
        self.x_values = []
        self.tau_values = []

        while (self.t <= tf):
            if controller is not None:
                tau = controller.get_control_output(self.x)
            else:
                tau = 0
            self.step(tau, dt, integrator=integrator)

        return self.t_values, self.x_values, self.tau_values

    def simulate_and_animate(self, t0, y0, tf, dt, controller=None, integrator="euler", save_video=False, fps=25, dpi=72):
        """
        simulate the pendulum and return an animation of the trajectory.
        The simulation is computed first; the returned object draws it in the browser
        (instant, with play/pause and a slider). Display it by putting `anim` at the end of a cell.
        With save_video=True, an mp4 is additionally rendered with matplotlib (slow).
        """
        T, X, U = self.simulate(t0, y0, tf, dt, controller=controller, integrator=integrator)
        if save_video:
            self.animate(T, X, fps=fps, dpi=dpi).save('pendulum_swingup.mp4', writer=mplanimation.FFMpegWriter(fps=fps, bitrate=1800))
        return T, X, U, PendulumAnimation(T, X, self.l)

    def animate(self, T, X, fps=25, dpi=72):
        """
        matplotlib animation of a precomputed trajectory (pendulum + phase space), subsampled to roughly
        `fps` frames per second. Used for saving videos; for viewing in the notebook use PendulumAnimation.
        """
        X = np.asarray(X)
        dt = T[1] - T[0] if len(T) > 1 else 1.0 / fps
        stride = max(1, int(round(1.0 / (fps * dt))))
        idx = np.arange(0, len(T), stride)
        ee_x, ee_y = self.forward_kinematics(X[:, 0])

        fig, (ax, ps_ax) = plt.subplots(1, 2, figsize=(10, 5), dpi=dpi, layout="constrained")
        ax.set_xlim(-1.5*self.l, 1.5*self.l)
        ax.set_ylim(-1.5*self.l, 1.5*self.l)
        ax.set_xlabel("x position [m]")
        ax.set_ylabel("y position [m]")
        ps_ax.set_xlim(-np.pi, 2*np.pi)
        ps_ax.set_ylim(-10, 10)
        ps_ax.set_xlabel("degree [rad]")
        ps_ax.set_ylabel("velocity [rad/s]")
        bar_plot, = ax.plot([], [], "-", lw=5, color="black")
        ee_plot, = ax.plot([], [], "o", markersize=25.0, color="blue")
        ps_plot, = ps_ax.plot([], [], "-", lw=1.0, color="blue")
        time_text = ax.text(0.02, 0.95, "", transform=ax.transAxes)
        # compute the layout once, then freeze it so it is not recomputed for every frame
        fig.canvas.draw()
        fig.set_layout_engine("none")
        plt.close(fig)  # prevent an extra static figure from being shown in the notebook

        artists = [bar_plot, ee_plot, ps_plot, time_text]

        def update(k):
            i = idx[k]
            ee_plot.set_data((ee_x[i],), (ee_y[i],))
            bar_plot.set_data([0, ee_x[i]], [0, ee_y[i]])
            ps_plot.set_data(X[:i+1, 0], X[:i+1, 1])
            time_text.set_text(f"t = {T[i]:.2f} s")
            return artists

        return FuncAnimation(fig, update, frames=len(idx), blit=True, repeat=False, interval=1000*stride*dt)

    def run_on_hardware_cloud(self, user_token, x0, tf, dt, controller=None, save_video = True):
        client = Client()
        session_token, livestream_url = client.start_experiment(
            user_token = user_token,
            experiment_type = "SimplePendulum",
            experiment_time = tf,
            preparation_time = 5.0,
            initial_position = [x0],
            record = True
        )
        client.set_impedance_controller_params([0.0], [0.0], session_token)
        meas_time = 0.0
        meas_dt = 0.0
        n = int(tf / dt)
        i = 0
        self.t_values = np.zeros(n)
        self.x_values = np.zeros((2,n))
        self.tau_values = np.zeros(n)
        self.des_tau_values = np.zeros(n)
        meas_dt_vec = np.zeros(n)

        while meas_time < tf and i < n:
            start_loop = time.time()
            meas_time += meas_dt

            # Measure data
            # the client returns one value per joint; this plant has a single joint
            measured_position = client.get_position(session_token)[0] # Measure position
            measured_velocity = client.get_velocity(session_token)[0] # Measure velocity
            measured_torque = client.get_torque(session_token)[0] # Measure torque

            # controller
            if controller is None:
                tau = 0.0
            else:
                tau = controller.get_control_output(np.array([measured_position, measured_velocity]))
                client.set_torque([tau], session_token)

            # add data to matrices
            self.t_values[i] = meas_time
            self.x_values[:,i] = np.array([measured_position, measured_velocity])
            self.tau_values[i] = measured_torque
            self.des_tau_values[i] = tau

            self.wait_for_control_loop_end(start_loop, dt)

            meas_dt = time.time() - start_loop
            meas_dt_vec[i] = meas_dt

            i = i + 1

        video_url = client.stop_experiment(session_token)

        if save_video:
            video_path = download_video(video_url)
        else:
            video_path = ""

        return self.t_values[:i], self.x_values[:,:i].T, self.tau_values[:i], self.des_tau_values[:i], video_url, video_path

    def wait_for_control_loop_end(self, start_loop, dt):
        """Delay ending a while loop so that it loops at a desired sampling time dt."""
        time_to_pass = start_loop + dt - time.time()
        if time_to_pass <= 0.0:
            return

        time.sleep(time_to_pass * 0.7) # sleep
        while time.time() - start_loop < dt: # busy waiting
            pass

def plot_timeseries(T, X, U):
    plt.plot(T, np.asarray(X).T[0], label=r"$\theta$")
    plt.plot(T, np.asarray(X).T[1], label=r"$\dot{\theta}$")
    plt.plot(T, U, label=r"$u$")
    plt.legend(loc="best")
    plt.show()
