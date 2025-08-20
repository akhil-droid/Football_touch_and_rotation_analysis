from dataclasses import dataclass
import numpy as np
from filterpy.kalman import KalmanFilter

@dataclass
class Det:
    x: float
    y: float
    w: float
    h: float
    conf: float

def dist2(a_xy, b_xy):
    dx = a_xy[0] - b_xy[0]
    dy = a_xy[1] - b_xy[1]
    return dx*dx + dy*dy

class KalmanPoint2D:
    """
    Constant-velocity Kalman filter for a 2D point (x,y).
    State: [x, y, vx, vy]
    Measurement: [x, y]
    """
    def __init__(self, dt, process_var=25.0, meas_var=100.0):
        self.dt = float(dt)
        self.f = KalmanFilter(dim_x=4, dim_z=2)
        dt = self.dt
        # State transition
        self.f.F = np.array([
            [1, 0, dt, 0 ],
            [0, 1, 0,  dt],
            [0, 0, 1,  0 ],
            [0, 0, 0,  1 ],
        ], dtype=float)
        # Measurement (we observe x, y)
        self.f.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=float)

        # Covariances
        self.f.P *= 1000.0
        self.f.R = np.eye(2) * float(meas_var)

        # Process noise (CV model)
        q = float(process_var)
        dt2 = dt*dt
        dt3 = dt2*dt/2
        dt4 = dt3*dt/2
        self.f.Q = np.array([
            [dt4, 0,   dt3, 0  ],
            [0,   dt4, 0,   dt3],
            [dt3, 0,   dt2, 0  ],
            [0,   dt3, 0,   dt2],
        ], dtype=float) * q

        self.initialized = False

    def predict(self):
        self.f.predict()
        return self.f.x.copy()

    def update(self, z=None):
        if z is not None:
            z = np.asarray(z, dtype=float)
            if not self.initialized:
                # Initialize state on first measurement
                self.f.x = np.array([z[0], z[1], 0., 0.], dtype=float)
                self.initialized = True
            else:
                self.f.update(z)
        else:
            # If not initialized and no measurement, nothing to do
            if not self.initialized:
                return None
        return self.f.x.copy()

    def predict_then_update(self, z=None):
        self.predict()
        return self.update(z=z)

    def xy(self):
        return float(self.f.x[0]), float(self.f.x[1])
