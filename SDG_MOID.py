import numpy as np

def semi_minor(a, e):
    return a * np.sqrt(1 - e**2)

def R_x(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s, c]])

def R_z(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, -s, 0],
                     [s, c, 0],
                     [0, 0, 1]])

def Q_0j(i, w, Omega):
    return R_z(Omega) @ R_x(i) @ R_z(w)

def PreComputeElements(orbit1, orbit2):
    """
    Pre-compute parameters to avoid redundant calculations and longer computation.
    orbit params: (a, e, i, w, Omega)
    Given angles in degrees, distances in km, no hyperbolas (e < 1)
    """
    a1, e1, i1, w1, Omega1 = orbit1
    a2, e2, i2, w2, Omega2 = orbit2

    if e1 >= 1:
        raise ValueError("Incompatible orbit 1 shape (Line or Hyperbola). Orbit 1 must be elliptical.")

    i1 = np.radians(i1)
    w1 = np.radians(w1)
    Omega1 = np.radians(Omega1)

    i2 = np.radians(i2)
    w2 = np.radians(w2)
    Omega2 = np.radians(Omega2)

    # semi-minor axes
    b1 = semi_minor(a1, e1)

    # Only need b2 if orbit2 is an ellipse
    if e2 < 1.0:
        b2 = semi_minor(a2, e2)
    else:
        b2 = None

    # perifocal to inertial
    Q1 = Q_0j(i1, w1, Omega1)
    Q2 = Q_0j(i2, w2, Omega2)

    Q12 = Q1.T @ Q2 # orbit2 in orbit1 perifocal frame

    # Get offset to the center of the orbit ellipse
    Offset = np.array([a1 * e1, 0, 0]) # orbit1 perifocal frame

    return {"a1": a1, "e1": e1, "i1": i1, "w1": w1, "Omega1": Omega1, "b1": b1, "Q1": Q1,
            "a2": a2, "e2": e2, "i2": i2, "w2": w2, "Omega2": Omega2, "b2": b2, "Q2": Q2,
            "Q12": Q12, "Offset": Offset}

def point_on_orbit(U2, precomp):
    """
    U2: Eccentric anomaly of orbit 2 in radians (for ellipse) or true anomaly (for hyperbola)
    precomp: dictionary from PreComputeElements
    """
    a2, e2 = precomp["a2"], precomp["e2"]
    Q12 = precomp["Q12"]
    Offset = precomp["Offset"]

    if e2 < 1.0:
        # For ellipse, U2 is eccentric anomaly
        E2 = U2
        b2 = precomp["b2"]

        # define the point along the orbit ellipse in perifocal frame of orbit2
        x2 = a2 * (np.cos(E2) - e2)
        y2 = b2 * np.sin(E2)
        z2 = 0.0

    else:
        # For hyperbola, U2 is true anomaly
        f2 = U2
        p2 = a2 * (1 - e2**2)
        r2 = p2 / (1.0 + e2 * np.cos(f2))
        x2 = r2 * np.cos(f2)
        y2 = r2 * np.sin(f2)
        z2 = 0.0
    
    # point in orbit2 perifocal frame
    r2_peri = np.array([x2, y2, z2])
    r2 = Q12 @ r2_peri

    # Shift to center of orbit1 ellipse
    P = r2 + Offset

    return P

def separate_point(P):
    """Separate the point into in plane and out-of-plane components."""
    x, y, z = P
    P_in = np.array([x, y])
    P_out = abs(z)

    return P_in, P_out

# for halley's method
def get_fu(u, a, b, alpha, beta):
    """
    P_in = (alpha, beta)
    """
    c2 = a**2 - b**2
    f_u = alpha * a * np.sin(u) - beta * b * np.cos(u) - c2 * np.sin(u) * np.cos(u)

    return f_u

def get_fu_prime(u, a, b, alpha, beta):
    c2 = a**2 - b**2
    f_u_prime = alpha * a * np.cos(u) + beta * b * np.sin(u) - c2 * np.cos(2*u)
    
    return f_u_prime

def get_fu_double_prime(u, a, b, alpha, beta):
    c2 = a**2 - b**2
    f_u_double_prime = -alpha * a * np.sin(u) + beta * b * np.cos(u) + 4.0 * c2 * np.sin(u) * np.cos(u)
    
    return f_u_double_prime

def halley_method(u, a, b, alpha, beta):
    f_u = get_fu(u, a, b, alpha, beta)
    f_u_prime = get_fu_prime(u, a, b, alpha, beta)
    f_u_double_prime = get_fu_double_prime(u, a, b, alpha, beta)

    # avoid division by zero
    denom = f_u_prime**2 - 0.5 * f_u * f_u_double_prime
    if abs(denom) < 1e-16:
        return u, f_u
    
    du = -(f_u * f_u_prime) / denom
    u_next = u + du

    return u_next, f_u

def solve_u(a, b, alpha, beta, tol=1e-12, max_iter=50):
    """
    Solve for eccentric anomaly u.
    If not in first quadrant, use symmetry to move to first quadrant.
    """
    low_bound = 0.0
    high_bound = np.pi / 2.0

    # initial guess
    u = np.arctan2(beta, alpha)

    for _ in range(max_iter):
        u_next, _ = halley_method(u, a, b, alpha, beta)

        if not (low_bound <= u_next <= high_bound):
            # If next guess is out of bounds, set to midpoint of bounds
            u_next = (low_bound + high_bound) / 2.0

        f_u_next = get_fu(u_next, a, b, alpha, beta)

        if f_u_next < 0:
            low_bound = u_next
        else:
            high_bound = u_next

        if abs(u_next - u) < tol:
            return u_next

        u = u_next

    return u

def compute_closest_point_2d(alpha, beta, a, b, tol=1e-12):

    # get original signs to map back to correct quadrants
    sign_x = 1.0 if alpha >= 0 else -1.0
    sign_y = 1.0 if beta >= 0 else -1.0

    alpha_pos = abs(alpha)
    beta_pos = abs(beta)

    u = solve_u(a, b, alpha_pos, beta_pos, tol)

    # get closest point in first quadrant
    x_closest = a * np.cos(u)
    y_closest = b * np.sin(u)

    # map back to original quadrant
    x_closest *= sign_x
    y_closest *= sign_y

    closest_point = np.array([x_closest, y_closest])

    # get in-plane distance
    distance_2d = np.sqrt((x_closest - alpha)**2 + (y_closest - beta)**2)

    # in [0, 2pi] range
    u = np.arctan2(y_closest / b, x_closest / a)
    if u < 0:
        u += 2 * np.pi

    return u, closest_point, distance_2d
    
def distance_point_to_orbit(P, precomp, tol=1e-12):
    """
    Get the minimum distance from point P to orbit1
    """

    P_in, P_out = separate_point(P)
    alpha, beta = P_in

    a1, b1 = precomp["a1"], precomp["b1"]

    u_closest, closest_point_in_plane, distance_2d = compute_closest_point_2d(alpha, beta, a1, b1, tol)

    # total distance
    distance = np.sqrt(distance_2d**2 + P_out**2)

    return u_closest, closest_point_in_plane, distance

def bounds_and_wrap(precomp):
    """
    Get the bounds for u2 based on the geometry of the problem, and handle wraparounds.
    For hyperbolas, need to limit bounds to asymptotes due to infinite range.
    """
    e2 = precomp["e2"]

    if e2 < 1.0:
        # For ellipse, bounds are [0, 2pi]
        low_bound = 0.0
        high_bound = 2 * np.pi
        periodic = True
        wrap = lambda x: x % (2 * np.pi)

    else:
        # For hyperbola, limit bounds to range around asymptotes

        # true anomaly
        f_inf = np.arccos(-1 / e2)

        low_bound = -f_inf + 1e-6 # avoid numerical issues
        high_bound = f_inf - 1e-6
        periodic = False

        # no wrapping needed for hyperbola
        wrap = lambda x: x
    
    return low_bound, high_bound, periodic, wrap

def hedo_moid(precomp, num_points=5000, tol=1e-8, max_iter=200):
    """
    Full Hedo MOID expanded for ellipses and hyperbolas.
    For ellipses, eccentric anomaly u2 is used as the parameter. For hyperbolas, true anomaly f2 is used.
    """

    low_bound, high_bound, periodic, wrap = bounds_and_wrap(precomp)

    def objective(u2):
        P = point_on_orbit(u2, precomp)
        _, _, d = distance_point_to_orbit(P, precomp, tol)
        return d

    # get initial coarse grid search points
    if periodic:
        end = False
    else:
        end = True
    u2_vals = np.linspace(low_bound, high_bound, num_points, endpoint=end)
    distances = np.array([objective(u2) for u2 in u2_vals])

    # find local minima ranges
    ranges = []
    if periodic:
        # For ellipse
        for i in range(num_points):
            prev_idx = (i - 1) % num_points
            next_idx = (i + 1) % num_points

            if distances[i] < distances[prev_idx] and distances[i] < distances[next_idx]:
                # if local minimum found, add range [] around it for later refinement
                low_bound = u2_vals[prev_idx]
                high_bound = u2_vals[next_idx]
                ranges.append((low_bound, high_bound))
    else:
        # For hyperbola
        for i in range (1, len(u2_vals) - 1):
            if distances[i] < distances[i - 1] and distances[i] < distances[i + 1]:
                low_bound = u2_vals[i - 1]
                high_bound = u2_vals[i + 1]
                ranges.append((u2_vals[i-1], u2_vals[i+1]))

    # refine ranges with golden section search
    conj = (np.sqrt(5) - 1) / 2
    best_u2 = None
    best_distance = float('inf')

    for (low_bound, high_bound) in ranges:
        a = low_bound
        b = high_bound

        # handle possible wraparounds
        if b < a:
            b += 2 * np.pi

        c = b - conj * (b - a)
        d = a + conj * (b - a)

        c_f = objective(c % (2 * np.pi))
        d_f = objective(d % (2 * np.pi))

        for _ in range(max_iter):
            if abs(b - a) < tol:
                break

            if c_f < d_f:
                b = d
                d = c
                d_f = c_f
                c = b - conj * (b - a)
                c_f = objective(c % (2 * np.pi))

            else:
                a = c
                c = d
                c_f = d_f
                d = a + conj * (b - a)
                d_f = objective(d % (2 * np.pi))

        # check if this range has the best solution so far
        u2_best = wrap((a + b) / 2)
        distance_best = objective(u2_best)

        if distance_best < best_distance:
            best_distance = distance_best
            best_u2 = u2_best

    return best_u2, best_distance

def true_anomaly_from_eccentric_anomaly(u, e):
    f = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(u / 2), np.sqrt(1 - e) * np.cos(u / 2))
    
    if f < 0:
        f += 2 * np.pi

    return f

if __name__ == "__main__":

    AU = 149597870.691 # km

    # (a km, e, i deg, w deg, Omega deg)
    earth = (1.4765067e8, 9.1669995e-3, 4.2422693e-3, 6.64375167e1, 1.4760836e1)
    apophis = (1.3793939e8, 1.9097084e-1, 3.3356539,    1.2919949e2,  2.0381969e2)
    yr4 = (3.7680703e8, 6.6164147e-1, 3.4001497,    1.3429905e2,  2.7147904e2)
    atlas = (-3.9552667e7, 6.1469268, 1.7512507e2, 1.2817255e2, 3.2228906e2)  


    cases = [("Q1:Earth–Apophis", earth, apophis),
             ("Q2:Earth–2024 YR4", earth, yr4),
             ("Q3:Apophis–2024 YR4", apophis, yr4),
             ("Q4:Earth–Atlas", earth, atlas)]

    num_points = 20000
    tol = 1e-12
    max_iter = 500

    for name, orbit1, orbit2 in cases:
        pre = PreComputeElements(orbit1, orbit2)

        u2_star, moid_km = hedo_moid(pre, num_points=num_points, tol=tol, max_iter=max_iter)

        P = point_on_orbit(u2_star, pre)
        u1_star, _, _ = distance_point_to_orbit(P, pre, tol)

        # Convert to AU
        moid_au = moid_km / AU

        print(f"\n{name}")
        print(f"  MOID (km): {moid_km:.10f}")
        print(f"  MOID (AU): {moid_au:.10f}")

        if pre["e2"] < 1.0:
            # For elliptical, we convert eccentric anomaly, u, to true anomaly, f.
            f1_star = true_anomaly_from_eccentric_anomaly(u1_star, pre["e1"])
            f2_star = true_anomaly_from_eccentric_anomaly(u2_star, pre["e2"])
            print(f"  f1 (rad): {f1_star:.10f}")
            print(f"  f2 (rad): {f2_star:.10f}")
        else:
            # For hyperbolic, u2 is already the true anomaly, so we only convert u1 to f1.
            f1_star = true_anomaly_from_eccentric_anomaly(u1_star, pre["e1"])
            print(f"  f1 = u1 (rad): {f1_star:.10f}")
            print(f"  f2 = u2 (rad): {u2_star:.10f}")
