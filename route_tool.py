import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2, numpy as np, torch, csv
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn
from skimage.morphology import skeletonize
from skimage.graph import route_through_array

SCALE = 0.75          # display size (lower it if the window is too big)
AUTO_R = 7            # px around a lost-road segment treated as blocked
USER_R = 15           # px around a stretch you mark as blocked
MIN_ROAD_SEG = 150
CORRIDOR = 4          # half-width of the drivable corridor around the road centreline
BLOCKS_FILE = "my_blocks.csv"
CACHE_FILE = "road_masks_cache.npz"

print("loading images and model...")
before = cv2.cvtColor(cv2.imread("before.png"), cv2.COLOR_BGR2RGB)
after  = cv2.cvtColor(cv2.imread("after.png"),  cv2.COLOR_BGR2RGB)
H, W = before.shape[:2]
ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
prep = get_preprocessing_fn("resnet34", pretrained="imagenet")
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("road_unet.pth", map_location="cpu")); model.eval()

def roads(img):
    x = prep(cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT))
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        return (torch.sigmoid(model(x))[0, 0].numpy()[:H, :W] > 0.5).astype(np.uint8)

if os.path.exists(CACHE_FILE):
    d = np.load(CACHE_FILE); mb, ma = d["mb"], d["ma"]
    print("loaded cached road masks")
else:
    print("running road model on before.png (about 20-30 s on CPU)...")
    mb = roads(before)
    print("running road model on after.png...")
    ma = roads(after)
    np.savez(CACHE_FILE, mb=mb, ma=ma)
print("building road network...")

lost = ((mb == 1) & (cv2.dilate(ma, np.ones((9, 9), np.uint8)) == 0)).astype(np.uint8)
nl, ll, ls, _ = cv2.connectedComponentsWithStats(lost, connectivity=8)
lost_clean = np.zeros_like(lost)
for j in range(1, nl):
    if ls[j, cv2.CC_STAT_AREA] >= MIN_ROAD_SEG:
        lost_clean[ll == j] = 1

skel = skeletonize(mb > 0).astype(np.uint8)
skel_pts = np.argwhere(skel > 0)
corridor = cv2.dilate(skel, cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (2*CORRIDOR+1, 2*CORRIDOR+1))) > 0
auto_block = cv2.dilate(lost_clean, cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (2*AUTO_R+1, 2*AUTO_R+1))) > 0

user_blocks = []      # list of (x, y) in full-image pixels
if os.path.exists(BLOCKS_FILE):
    user_blocks = [(int(r["x"]), int(r["y"])) for r in csv.DictReader(open(BLOCKS_FILE))]

def mask_of(idx):
    m = np.zeros((H, W), np.uint8)
    for i in idx:
        cv2.circle(m, user_blocks[i], USER_R, 1, -1)
    return m > 0

def user_mask():
    return mask_of(range(len(user_blocks)))

def block_groups():
    """Group clicks that touch each other into zones."""
    n = len(user_blocks)
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            dx = user_blocks[i][0] - user_blocks[j][0]
            dy = user_blocks[i][1] - user_blocks[j][1]
            if dx * dx + dy * dy <= (2 * USER_R + 6) ** 2:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())

def cost_map(blocked):
    c = np.full((H, W), np.inf, np.float64)     # off-road and blocked = impassable
    c[corridor & ~blocked] = 1.0
    return c

def snap(x, y):
    d = (skel_pts[:, 0] - y) ** 2 + (skel_pts[:, 1] - x) ** 2
    k = int(np.argmin(d))
    return tuple(skel_pts[k]), float(np.sqrt(d[k]))      # (row, col), distance

def find_route(start, end, blocked):
    c = cost_map(blocked)
    if not np.isfinite(c[start]) or not np.isfinite(c[end]):
        return None, None          # start or end sits inside a blocked zone
    try:
        path, total = route_through_array(c, start, end, fully_connected=True, geometric=True)
    except ValueError:
        return None, None          # no connected path exists
    return path, total

state = dict(points=[], mode="route", route_open=None, route_block=None, msg="", clusters=[])

def draw():
    canvas = after.copy()
    canvas[auto_block & (skel > 0)] = [255, 0, 0]
    um = user_mask()
    ov = canvas.copy(); ov[um] = [255, 0, 255]
    canvas = cv2.addWeighted(ov, 0.5, canvas, 0.5, 0)
    for key, col in (("route_open", (255, 255, 0)), ("route_block", (0, 255, 0))):
        p = state[key]
        if p:
            for r, c in p:
                cv2.circle(canvas, (c, r), 2 if key == "route_block" else 1, col, -1)
    for k, (x, y) in enumerate(state["points"]):
        cv2.circle(canvas, (x, y), 9, (0, 255, 255) if k == 0 else (255, 128, 0), 3)
    for k, cx, cy in state["clusters"]:                      # empty now, kept so old code still works
        cv2.putText(canvas, str(k), (cx + 18, cy - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
        cv2.putText(canvas, str(k), (cx + 18, cy - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    show = cv2.resize(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), None, fx=SCALE, fy=SCALE)
    mode = "BLOCK-MARKING" if state["mode"] == "block" else "ROUTE"
    lines = ["mode: %s | left-click: %s" % (mode, "mark damaged road" if state["mode"] == "block" else "set start, then end"),
             "b mode  r route  u undo block  c clear points  s save blocks  p save picture  q quit",
             "red = lost road (costly), magenta = your damaged roads (costly), yellow = shortest route, green = route avoiding damage",
             state["msg"]]
    for k, t in enumerate(lines):
        cv2.putText(show, t, (8, 18 + 20*k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(show, t, (8, 18 + 20*k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    state["last"] = show
    cv2.imshow("route", show)

def describe(p, t, to):
    return "route %.0f px (+%.0f%%)" % (t, 100 * (t - to) / max(to, 1)) if p else "NO ROUTE"

def diagnose(s, e, po, to):
    on_path = np.zeros((H, W), np.uint8)
    for r, c in po:
        on_path[r, c] = 1
    on_path = cv2.dilate(on_path, np.ones((3, 3), np.uint8)) > 0
    all_idx = list(range(len(user_blocks)))
    print("\nDIAGNOSIS (open route is %.0f px). Which blocks cut it?" % to)
    p, t = find_route(s, e, auto_block)
    print("  with only the red lost roads: %s" % describe(p, t, to))
    p, t = find_route(s, e, mask_of(all_idx))
    print("  with only your blocks:        %s" % describe(p, t, to))
    k = 0
    for g in block_groups():
        if not (mask_of(g) & on_path).any():
            continue
        k += 1
        cx = int(np.mean([user_blocks[i][0] for i in g]))
        cy = int(np.mean([user_blocks[i][1] for i in g]))
        state["clusters"].append((k, cx, cy))
        gs = set(g)
        rest = [i for i in all_idx if i not in gs]
        p, t = find_route(s, e, auto_block | mask_of(rest))
        print("  zone %d (x=%d, y=%d, %d clicks) removed alone: %s" % (k, cx, cy, len(g), describe(p, t, to) if p else "still NO ROUTE"))
    print("zones the open route crosses are numbered on the picture.")
    print("'still NO ROUTE' means other blocks also cut it, so one zone alone is not the cause.\n")

def compute():
    if len(state["points"]) < 2:
        state["msg"] = "set a start and an end first"; return
    print("searching...")
    state["clusters"] = []
    (sx, sy), (ex, ey) = state["points"][:2]
    s, ds = snap(sx, sy); e, de = snap(ex, ey)
    blocked = auto_block | user_mask()
    po, to = find_route(s, e, np.zeros((H, W), bool))
    pb, tb = find_route(s, e, blocked)
    state["route_open"], state["route_block"] = po, pb
    msg = "snapped %.0f / %.0f px to road. " % (ds, de)
    if po is None:
        msg += "no route even with nothing blocked (network gap)."
    elif pb is None:
        msg += "NO ROUTE with blocks. open route %.0f px." % to
    else:
        msg += "open %.0f px, avoiding blocks %.0f px (+%.0f%%)" % (to, tb, 100 * (tb - to) / max(to, 1))
    state["msg"] = msg
    print(msg)
    if po is not None and pb is None:
        print("diagnosing, this can take 10-30 s...")
        diagnose(s, e, po, to)

def on_mouse(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    fx, fy = int(x / SCALE), int(y / SCALE)
    if state["mode"] == "block":
        user_blocks.append((fx, fy))
    else:
        if len(state["points"]) >= 2:
            state["points"] = []; state["route_open"] = state["route_block"] = None; state["clusters"] = []
        state["points"].append((fx, fy))
    draw()

cv2.namedWindow("route")
cv2.setMouseCallback("route", on_mouse)
draw()
print("ready: click a start and an end, then press r")
while True:
    key = cv2.waitKey(50) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("b"):
        state["mode"] = "block" if state["mode"] == "route" else "route"
    elif key == ord("r"):
        compute()
    elif key == ord("u") and user_blocks:
        user_blocks.pop()
    elif key == ord("c"):
        state["points"] = []; state["route_open"] = state["route_block"] = None; state["msg"] = ""; state["clusters"] = []
    elif key == ord("s"):
        with open(BLOCKS_FILE, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["x", "y"]); w.writerows(user_blocks)
        state["msg"] = "saved %d blocks to %s" % (len(user_blocks), BLOCKS_FILE)
    elif key == ord("p") and "last" in state:
        cv2.imwrite("route_result.png", state["last"])
        state["msg"] = "saved route_result.png"
    if key != 255:
        draw()

cv2.destroyAllWindows()