"""
Rescue planning tool (decision support, not a validated life-safety system).

Needs these files in the same folder:
  before.png, after.png, road_unet.pth, building_unet.pth, damage_buildings.csv
Optional: road_masks_cache.npz (from route_tool.py), my_blocks.csv (your damaged roads)

Keys:  r route mode | m team-plan mode | b mark damaged roads | u undo | c clear
       s save damaged roads | e export plan CSV | v toggle building colours
       p save picture | q quit
"""
import os, csv
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

# ---------------- settings you may change ----------------
SCALE = 0.75            # window size (lower it if the window is too big)
AUTO_R = 7              # px around a lost-road segment treated as damaged road
USER_R = 15             # px around each click when you mark damaged road
MIN_ROAD_SEG = 150      # ignore lost-road specks smaller than this
PENALTY = 8.0           # cost of driving on damaged road (normal road = 1)
BRIDGE_PX = 30          # join road pieces whose closest points are nearer than this (one link per pair)
BRIDGE_COST = 3.0       # extra cost of those joins
PRIO_DESTROYED = 1.5    # weight of destroyed buildings (damaged = 1.0). 1.0 = no priority
MAX_SNAP = 120          # a building farther than this from the road network the teams are on is not routed to
MPP = None              # metres per pixel if you know it, e.g. 0.3. None = report pixels
# ----------------------------------------------------------

BLOCKS_FILE = "my_blocks.csv"
ROAD_CACHE = "road_masks_cache.npz"
BLDG_CACHE = "building_mask_cache.npz"
DAMAGE_CSV = "damage_buildings.csv"

COLORS = {"intact": (0, 200, 0), "damaged": (255, 160, 0), "destroyed": (255, 255, 0)}
TEAM_COLORS = [(0, 255, 255), (80, 120, 255), (255, 255, 255), (180, 90, 255),
               (150, 255, 0), (255, 130, 200), (255, 200, 120), (120, 255, 180)]

G = {}                  # all loaded data
user_blocks = []        # (x, y) clicks marking damaged road


def fmt(v):
    return "%.0f m" % (v * MPP) if MPP else "%.0f px" % v


# ---------------------------------------------------------------- loading
def predict_mask(model_path, img):
    import torch
    import segmentation_models_pytorch as smp
    from segmentation_models_pytorch.encoders import get_preprocessing_fn
    H, W = img.shape[:2]
    ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
    prep = get_preprocessing_fn("resnet34", pretrained="imagenet")
    m = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
    m.load_state_dict(torch.load(model_path, map_location="cpu")); m.eval()
    x = prep(cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT))
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        return (torch.sigmoid(m(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)


def init():
    print("loading images...")
    after = cv2.cvtColor(cv2.imread("after.png"), cv2.COLOR_BGR2RGB)
    H, W = after.shape[:2]
    before_box = []

    def get_before():
        if not before_box:
            before_box.append(cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB))
        return before_box[0]

    if os.path.exists(ROAD_CACHE):
        d = np.load(ROAD_CACHE); mb, ma = d["mb"], d["ma"]
        print("loaded cached road masks")
    else:
        print("running road model on before.png and after.png (about a minute on CPU)...")
        mb = predict_mask("road_unet.pth", get_before())
        ma = predict_mask("road_unet.pth", after)
        np.savez(ROAD_CACHE, mb=mb, ma=ma)
    if os.path.exists(BLDG_CACHE):
        bmask = np.load(BLDG_CACHE)["bmask"]
        print("loaded cached building mask")
    else:
        print("running building model on before.png (about 30 s on CPU)...")
        bmask = predict_mask("building_unet.pth", get_before())
        np.savez(BLDG_CACHE, bmask=bmask)

    # roads the model lost between before and after = damaged road
    lost = ((mb == 1) & (cv2.dilate(ma, np.ones((9, 9), np.uint8)) == 0)).astype(np.uint8)
    nl, ll, ls, _ = cv2.connectedComponentsWithStats(lost, connectivity=8)
    lost_clean = np.zeros_like(lost)
    for j in range(1, nl):
        if ls[j, cv2.CC_STAT_AREA] >= MIN_ROAD_SEG:
            lost_clean[ll == j] = 1
    auto_block = cv2.dilate(lost_clean, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * AUTO_R + 1, 2 * AUTO_R + 1))) > 0

    # road network = skeleton pixels
    skel = skeletonize(mb > 0).astype(np.uint8)
    pts = np.argwhere(skel > 0)                       # (row, col)
    V = len(pts)
    idx = -np.ones((H, W), np.int64)
    idx[pts[:, 0], pts[:, 1]] = np.arange(V)
    ea, eb, es = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r2, c2 = pts[:, 0] + dr, pts[:, 1] + dc
        ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
        a = np.nonzero(ok)[0]
        b = idx[r2[a], c2[a]]
        m = b >= 0
        ea.append(a[m]); eb.append(b[m]); es.append(np.full(int(m.sum()), np.hypot(dr, dc)))
    ea, eb, es = np.concatenate(ea), np.concatenate(eb), np.concatenate(es)
    base = coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(V, V))
    ncomp, comp = connected_components(base, directed=False)

    xy = pts[:, ::-1].astype(float)                   # (x, y)
    tree = cKDTree(xy)
    pr = tree.query_pairs(BRIDGE_PX, output_type="ndarray")
    if len(pr):
        pr = pr[comp[pr[:, 0]] != comp[pr[:, 1]]]
    if len(pr):
        d = np.hypot(*(xy[pr[:, 0]] - xy[pr[:, 1]]).T)
        ca, cb = comp[pr[:, 0]], comp[pr[:, 1]]
        key = np.minimum(ca, cb).astype(np.int64) * ncomp + np.maximum(ca, cb)
        order = np.lexsort((d, key))                   # by piece pair, then by distance
        ks = key[order]
        first = np.ones(len(order), bool); first[1:] = ks[1:] != ks[:-1]
        sel = order[first]                             # closest link for each pair of pieces
        ba, bb, bd = pr[sel, 0], pr[sel, 1], d[sel]
    else:
        ba = bb = np.zeros(0, np.int64); bd = np.zeros(0)
    _, comp2 = connected_components(coo_matrix(
        (np.ones(len(ea) + len(ba)), (np.concatenate([ea, ba]), np.concatenate([eb, bb]))),
        shape=(V, V)), directed=False)
    sizes = np.bincount(comp2)
    print("road network: %d pixels, %d pieces before joining small gaps, %d after; largest piece %.0f%%"
          % (V, ncomp, len(sizes), 100 * sizes.max() / V))

    # buildings with damage labels
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bmask, connectivity=8)
    bld, mismatch = [], 0
    for r in csv.DictReader(open(DAMAGE_CSV)):
        i = int(r["id"])
        if i >= n or abs(int(stats[i, cv2.CC_STAT_AREA]) - int(r["area_px"])) > 2:
            mismatch += 1
            continue
        x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        ys, xs = np.nonzero(labels[y0:y0 + h, x0:x0 + w] == i)
        step = max(1, len(ys) // 400)
        q = np.stack([xs[::step] + x0, ys[::step] + y0], 1).astype(float)
        d, j = tree.query(q)
        k = int(np.argmin(d))
        bld.append(dict(id=i, label=r["label"], area=int(stats[i, cv2.CC_STAT_AREA]),
                        bbox=(int(x0), int(y0), int(w), int(h)), node=int(j[k]), snap=float(d[k]),
                        snap0=float(d[k]), node0=int(j[k]), q=q))
    if mismatch:
        print("WARNING: %d buildings in %s do not match the building mask (ids or areas differ)."
              % (mismatch, DAMAGE_CSV))
        print("         Re-run combined_damage.py, delete %s and try again." % BLDG_CACHE)
    targets = [dict(b, w=PRIO_DESTROYED if b["label"] == "destroyed" else 1.0)
               for b in bld if b["label"] in ("damaged", "destroyed")]
    print("buildings: %d labelled, %d to visit (damaged %d, destroyed %d)" % (
        len(bld), len(targets),
        sum(t["label"] == "damaged" for t in targets), sum(t["label"] == "destroyed" for t in targets)))

    G.update(after=after, H=H, W=W, pts=pts, V=V, tree=tree, comp=comp2, E=dict(ea=ea, eb=eb, es=es, ba=ba, bb=bb, bd=bd),
             auto_block=auto_block, skel=skel, labels=labels, bld=bld, targets=targets,
             dirty=True, show_b=True, plain=None, pen=None, node_blocked=None)
    G["base_b"], G["base_nb"] = make_bases()


# ---------------------------------------------------------------- network
def user_mask():
    m = np.zeros((G["H"], G["W"]), np.uint8)
    for x, y in user_blocks:
        cv2.circle(m, (x, y), USER_R, 1, -1)
    return m > 0


def build_graph(cost):
    E, V = G["E"], G["V"]
    a, b = E["ea"], E["eb"]
    rows, cols, ws = [a], [b], [E["es"] * (cost[a] + cost[b]) / 2]
    if len(E["ba"]):
        ba, bb = E["ba"], E["bb"]
        rows.append(ba); cols.append(bb)
        ws.append(E["bd"] * BRIDGE_COST * (cost[ba] + cost[bb]) / 2)
    return coo_matrix((np.concatenate(ws), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(V, V)).tocsr()


def ensure_graph():
    if not G["dirty"]:
        return
    pts = G["pts"]
    blocked = G["auto_block"] | user_mask()
    nb = blocked[pts[:, 0], pts[:, 1]]
    G["node_blocked"] = nb
    G["pen"] = build_graph(np.where(nb, PENALTY, 1.0))
    G["plain"] = build_graph(np.ones(G["V"]))
    G["dirty"] = False


def snap_node(x, y):
    d, j = G["tree"].query([float(x), float(y)])
    return int(j), float(d)


def path_between(pred_row, src, dst):
    p = [dst]
    guard = 0
    while p[-1] != src:
        n = pred_row[p[-1]]
        if n < 0 or guard > G["V"]:
            return None
        p.append(int(n)); guard += 1
    return p[::-1]


def path_stats(nodes):
    p = G["pts"][nodes]
    steps = np.hypot(*np.diff(p, axis=0).T) if len(p) > 1 else np.zeros(0)
    return float(steps.sum()), int(G["node_blocked"][nodes].sum()), int((steps > 1.5).sum())


def two_point_route(p1, p2):
    ensure_graph()
    s, ds = snap_node(*p1)
    e, de = snap_node(*p2)
    _, pr1 = dijkstra(G["plain"], directed=False, indices=s, return_predecessors=True)
    _, pr2 = dijkstra(G["pen"], directed=False, indices=s, return_predecessors=True)
    shortest = path_between(pr1, s, e)
    least = path_between(pr2, s, e)
    return dict(shortest=shortest, least=least, snap=(ds, de))


# ---------------------------------------------------------------- planning
def plan(team_xy):
    """Assign damaged buildings to teams and order each team's visits."""
    ensure_graph()
    K = len(team_xy)
    tn = [snap_node(x, y)[0] for x, y in team_xy]
    comp = G["comp"]
    sizes = np.bincount(comp)
    team_sizes = [100.0 * sizes[comp[n]] / G["V"] for n in tn]
    sub = np.nonzero(np.isin(comp, list(set(comp[tn]))))[0]
    subtree = cKDTree(G["pts"][sub][:, ::-1].astype(float))
    for t in G["targets"]:                              # nearest road in the teams' own network
        d, j = subtree.query(t["q"])
        k = int(np.argmin(d))
        t["node"], t["snap"] = int(sub[j[k]]), float(d[k])
    targets = [t for t in G["targets"] if t["snap"] <= MAX_SNAP]
    far = [t for t in G["targets"] if t["snap"] > MAX_SNAP]
    resnapped = sum(1 for t in targets if comp[t["node0"]] not in set(comp[tn]))   # first-choice road was another piece
    N = len(targets)
    srcs = tn + [t["node"] for t in targets]
    dist, pred = dijkstra(G["pen"], directed=False, indices=srcs, return_predecessors=True)
    D = dist[:, srcs]
    w = [t["w"] for t in targets]

    def route_J(k, order):
        pos, t, sumw = k, 0.0, 0.0
        for tg in order:
            d = D[pos, K + tg]
            if not np.isfinite(d):
                return np.inf, np.inf
            t += d; sumw += w[tg] * t; pos = K + tg
        return (t + sumw / len(order), t) if order else (0.0, 0.0)

    reach = [t for t in range(N) if np.isfinite(D[:K, K + t]).any()]
    unreachable = [targets[t] for t in range(N) if t not in set(reach)]
    mind = {t: float(np.min(D[:K, K + t])) for t in reach}
    order_t = sorted(reach, key=lambda t: (-w[t], -mind[t]))

    routes = [[] for _ in range(K)]
    Ls, Js = [0.0] * K, [0.0] * K

    def best_insert(k, r, t):
        best = None
        for pos in range(len(r) + 1):
            J, L = route_J(k, r[:pos] + [t] + r[pos:])
            if np.isfinite(J) and (best is None or J < best[0]):
                best = (J, L, pos)
        return best

    for t in order_t:                                   # greedy: finish soonest, then cheapest
        best = None
        for k in range(K):
            bi = best_insert(k, routes[k], t)
            if bi is None:
                continue
            newLs = Ls[:]; newLs[k] = bi[1]
            key = (max(newLs), bi[0] - Js[k])
            if best is None or key < best[0]:
                best = (key, k, bi)
        if best is None:
            unreachable.append(targets[t]); continue
        _, k, (J, L, pos) = best
        routes[k].insert(pos, t); Ls[k], Js[k] = L, J

    def improve_route(k):
        r = routes[k]
        bJ, bL = route_J(k, r)
        improved = True
        while improved and len(r) > 1:
            improved = False
            for i in range(len(r)):
                for j in range(i + 1, len(r)):
                    cand = r[:i] + r[i:j + 1][::-1] + r[j + 1:]
                    J, L = route_J(k, cand)
                    if J < bJ - 1e-9:
                        r, bJ, bL, improved = cand, J, L, True
            for i in range(len(r)):
                t = r[i]; rest = r[:i] + r[i + 1:]
                for pos in range(len(rest) + 1):
                    if pos == i:
                        continue
                    cand = rest[:pos] + [t] + rest[pos:]
                    J, L = route_J(k, cand)
                    if J < bJ - 1e-9:
                        r, bJ, bL, improved = cand, J, L, True
                        break
        routes[k] = r
        Js[k], Ls[k] = bJ, bL

    for k in range(K):
        improve_route(k)
    for _ in range(3):                                   # try moving a stop to another team
        moved = False
        for k in range(K):
            for t in list(routes[k]):
                for k2 in range(K):
                    if k2 == k or t not in routes[k]:
                        continue
                    rest = [x for x in routes[k] if x != t]
                    Jk, Lk = route_J(k, rest)
                    bi = best_insert(k2, routes[k2], t)
                    if bi is None or not np.isfinite(Jk):
                        continue
                    newLs, newJs = Ls[:], Js[:]
                    newLs[k], newJs[k] = Lk, Jk
                    newLs[k2], newJs[k2] = bi[1], bi[0]
                    better = max(newLs) < max(Ls) - 1e-6 or (
                        max(newLs) <= max(Ls) + 1e-6 and sum(newJs) < sum(Js) - 1e-6)
                    if better:
                        routes[k] = rest
                        routes[k2].insert(bi[2], t)
                        Ls, Js = newLs, newJs
                        moved = True
        if not moved:
            break
        for k in range(K):
            improve_route(k)

    teams = []
    for k in range(K):
        nodes, stops, pos, cum = [], [], k, 0.0
        for t in routes[k]:
            leg = path_between(pred[pos], srcs[pos], srcs[K + t])
            nodes += leg if not nodes else leg[1:]
            cum += D[pos, K + t]
            stops.append(dict(target=targets[t], arrival=cum, node=srcs[K + t]))
            pos = K + t
        if not nodes:
            nodes = [tn[k]]
        length, dam, gaps = path_stats(nodes)
        walk = sum(s["target"]["snap"] for s in stops)
        teams.append(dict(start=tn[k], nodes=nodes, stops=stops, cost=cum, length=length,
                          damaged_px=dam, gaps=gaps, walk=walk))
    return dict(teams=teams, unreachable=unreachable, far=far, resnapped=resnapped, team_sizes=team_sizes)


def summarize(res):
    lines = []
    tot = sum(len(t["stops"]) for t in res["teams"])
    lines.append("PLAN: %d buildings assigned to %d teams" % (tot, len(res["teams"])))
    for k, t in enumerate(res["teams"], 1):
        nd = sum(s["target"]["label"] == "destroyed" for s in t["stops"])
        lines.append("  team %d: %2d stops (%d destroyed), travel %s, %s on damaged road, %d gap crossings, %s on foot from road"
                     % (k, len(t["stops"]), nd, fmt(t["length"]), fmt(t["damaged_px"]), t["gaps"], fmt(t["walk"])))
    small = [k + 1 for k, v in enumerate(res["team_sizes"]) if v < 50]
    if small:
        lines.append("  WARNING: team(s) %s sit on a small disconnected piece of road; move them onto the main roads" % small)
    if res["resnapped"]:
        lines.append("  %d buildings were attached to the teams' road network because their nearest road piece is disconnected"
                     % res["resnapped"])
    if res["unreachable"]:
        lines.append("  NOT reachable by road network: building ids %s"
                     % [s["id"] for s in res["unreachable"]])
    if res["far"]:
        lines.append("  too far from any mapped road (>%d px): building ids %s"
                     % (MAX_SNAP, [s["id"] for s in res["far"]]))
    return lines


def export_plan(res, path="plan_routes.csv"):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["team", "stop", "building_id", "label", "arrival_cost", "access_x", "access_y", "walk_from_road"])
        for k, t in enumerate(res["teams"], 1):
            for i, s in enumerate(t["stops"], 1):
                py, px = G["pts"][s["node"]]
                w.writerow([k, i, s["target"]["id"], s["target"]["label"], round(s["arrival"], 1), int(px), int(py),
                            round(s["target"]["snap"], 1)])
    return path


# ---------------------------------------------------------------- drawing
def make_bases():
    after = G["after"]
    lost_line = cv2.dilate((G["auto_block"] & (G["skel"] > 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    nb = after.copy()
    nb[lost_line] = [255, 0, 0]
    ov = nb.copy()
    for b in G["bld"]:
        x0, y0, w, h = b["bbox"]
        sub = G["labels"][y0:y0 + h, x0:x0 + w] == b["id"]
        ov[y0:y0 + h, x0:x0 + w][sub] = COLORS.get(b["label"], (200, 200, 200))
    wb = cv2.addWeighted(ov, 0.40, nb, 0.60, 0)
    for b in G["bld"]:
        x0, y0, w, h = b["bbox"]
        sub = (G["labels"][y0:y0 + h, x0:x0 + w] == b["id"]).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(wb, cnts, -1, COLORS.get(b["label"], (200, 200, 200)), 2, offset=(x0, y0))
    return wb, nb


state = dict(mode="route", clicks=[], route=None, team_n=None, team_xy=[], plan=None, msg="", last=None)


def polyline(canvas, nodes, color, thick):
    p = G["pts"][nodes][:, ::-1].astype(np.int32).reshape(-1, 1, 2)
    if len(p) > 1:
        cv2.polylines(canvas, [p], False, (0, 0, 0), thick + 2)
        cv2.polylines(canvas, [p], False, color, thick)
        q = p.reshape(-1, 2)
        for i in np.nonzero(np.hypot(*np.diff(q.astype(float), axis=0).T) > 1.5)[0]:
            cv2.line(canvas, tuple(int(v) for v in q[i]), tuple(int(v) for v in q[i + 1]), (255, 255, 255), 2)


def draw():
    base = G["base_b"] if G["show_b"] else G["base_nb"]
    canvas = base.copy()
    if user_blocks:
        ov = canvas.copy(); ov[user_mask()] = [255, 0, 255]
        canvas = cv2.addWeighted(ov, 0.5, canvas, 0.5, 0)
    r = state["route"]
    if r:
        if r["shortest"]:
            polyline(canvas, r["shortest"], (255, 255, 0), 2)
        if r["least"]:
            polyline(canvas, r["least"], (0, 255, 0), 4)
    for k, (x, y) in enumerate(state["clicks"]):
        cv2.circle(canvas, (x, y), 9, (0, 255, 255) if k == 0 else (255, 128, 0), 3)
    if state["plan"]:
        for k, t in enumerate(state["plan"]["teams"]):
            col = TEAM_COLORS[k % len(TEAM_COLORS)]
            polyline(canvas, t["nodes"], col, 4)
            for i, s in enumerate(t["stops"], 1):
                py, px = G["pts"][s["node"]]
                cv2.circle(canvas, (int(px), int(py)), 11, (0, 0, 0), -1)
                cv2.circle(canvas, (int(px), int(py)), 9, col, -1)
                cv2.putText(canvas, str(i), (int(px) - 6, int(py) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
    if state["plan"]:
        for b in state["plan"]["unreachable"] + state["plan"]["far"]:
            x0, y0, w, h = b["bbox"]
            cx, cy = x0 + w // 2, y0 + h // 2
            cv2.line(canvas, (cx - 14, cy - 14), (cx + 14, cy + 14), (0, 0, 0), 7)
            cv2.line(canvas, (cx - 14, cy + 14), (cx + 14, cy - 14), (0, 0, 0), 7)
            cv2.line(canvas, (cx - 14, cy - 14), (cx + 14, cy + 14), (255, 255, 255), 3)
            cv2.line(canvas, (cx - 14, cy + 14), (cx + 14, cy - 14), (255, 255, 255), 3)
    for k, (x, y) in enumerate(state["team_xy"]):
        col = TEAM_COLORS[k % len(TEAM_COLORS)]
        cv2.rectangle(canvas, (x - 12, y - 12), (x + 12, y + 12), (0, 0, 0), 5)
        cv2.rectangle(canvas, (x - 12, y - 12), (x + 12, y + 12), col, 2)
        cv2.putText(canvas, "T%d" % (k + 1), (x - 11, y - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(canvas, "T%d" % (k + 1), (x - 11, y - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    show = cv2.resize(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), None, fx=SCALE, fy=SCALE)
    mode_help = {
        "route": "ROUTE: click start, then end",
        "plan": "PLAN: click each team's location (%s)" % (
            "press m to set number of teams" if state["team_n"] is None else
            "%d of %d placed" % (len(state["team_xy"]), state["team_n"])),
        "block": "MARK DAMAGED ROAD: click along damaged roads"}[state["mode"]]
    lines = ["mode: " + mode_help,
             "r route  m plan teams  b mark damaged road  u undo  c clear  s save  e export  v buildings  p picture  q quit",
             "buildings: green intact, orange damaged, yellow destroyed | roads: red = lost, magenta = marked damaged",
             "route: yellow = shortest, green = least damage | plan: one colour per team, numbers = visit order | white X = not reachable, white link = assumed gap in road",
             state["msg"]]
    for k, t in enumerate(lines):
        cv2.putText(show, t, (8, 18 + 19 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3)
        cv2.putText(show, t, (8, 18 + 19 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
    state["last"] = show
    cv2.imshow("rescue", show)


def reset_results():
    state["route"] = None; state["plan"] = None


def finish_route():
    r = two_point_route(*state["clicks"][:2])
    state["route"] = r
    if r["shortest"] is None or r["least"] is None:
        state["msg"] = "no connected road between these points (gap in the mapped network)"
    else:
        ls, ds, _ = path_stats(r["shortest"]); ll, dl, gl = path_stats(r["least"])
        state["msg"] = "shortest %s (%s on damaged road) | least damage %s (%s on damaged road, %d gap crossings), %+.0f%% longer" % (
            fmt(ls), fmt(ds), fmt(ll), fmt(dl), gl, 100 * (ll - ls) / max(ls, 1))
    print(state["msg"])


def finish_plan():
    print("planning...")
    res = plan(state["team_xy"])
    state["plan"] = res
    lines = summarize(res)
    state["msg"] = lines[0]
    print("\n".join(lines))
    print("press e to export the plan as plan_routes.csv\n")


def on_mouse(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    fx, fy = int(x / SCALE), int(y / SCALE)
    if state["mode"] == "block":
        user_blocks.append((fx, fy)); G["dirty"] = True; reset_results()
        state["msg"] = "%d damaged-road marks (press s to save)" % len(user_blocks)
    elif state["mode"] == "route":
        if len(state["clicks"]) >= 2:
            state["clicks"] = []; state["route"] = None
        state["clicks"].append((fx, fy))
        if len(state["clicks"]) == 2:
            finish_route()
    else:
        if state["team_n"] is None:
            state["msg"] = "press m first to say how many teams"
        else:
            if len(state["team_xy"]) >= state["team_n"]:
                state["team_xy"] = []; state["plan"] = None
            state["team_xy"].append((fx, fy))
            if len(state["team_xy"]) == state["team_n"]:
                finish_plan()
    draw()


def ask_team_count():
    try:
        n = int(input("How many rescue teams? (1-8): ").strip())
    except ValueError:
        print("not a number"); return None
    return max(1, min(8, n))


def main():
    init()
    if os.path.exists(BLOCKS_FILE):
        for r in csv.DictReader(open(BLOCKS_FILE)):
            user_blocks.append((int(r["x"]), int(r["y"])))
        print("loaded %d marked damaged roads from %s" % (len(user_blocks), BLOCKS_FILE))
    cv2.namedWindow("rescue")
    cv2.setMouseCallback("rescue", on_mouse)
    draw()
    print("ready. r = route between two points, m = plan routes for several teams")
    while True:
        key = cv2.waitKey(50) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            state["mode"] = "route"; state["clicks"] = []; state["route"] = None
        elif key == ord("m"):
            n = ask_team_count()
            if n:
                state.update(mode="plan", team_n=n, team_xy=[], plan=None)
                state["msg"] = "click the current location of team 1 of %d" % n
        elif key == ord("b"):
            state["mode"] = "block"
        elif key == ord("u"):
            if state["mode"] == "block" and user_blocks:
                user_blocks.pop(); G["dirty"] = True; reset_results()
            elif state["mode"] == "plan" and state["team_xy"]:
                state["team_xy"].pop(); state["plan"] = None
        elif key == ord("c"):
            state.update(clicks=[], route=None, team_xy=[], plan=None, msg="")
        elif key == ord("s"):
            with open(BLOCKS_FILE, "w", newline="") as f:
                w = csv.writer(f); w.writerow(["x", "y"]); w.writerows(user_blocks)
            state["msg"] = "saved %d marks to %s" % (len(user_blocks), BLOCKS_FILE)
        elif key == ord("e"):
            if state["plan"]:
                state["msg"] = "exported " + export_plan(state["plan"])
            else:
                state["msg"] = "make a plan first (press m)"
        elif key == ord("v"):
            G["show_b"] = not G["show_b"]
        elif key == ord("p") and state["last"] is not None:
            cv2.imwrite("rescue_result.png", state["last"])
            state["msg"] = "saved rescue_result.png"
        if key != 255:
            draw()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()