/*
 * PullGuard - SINGLE FILE VERSION (detector + app in one main.c, no header files needed).
 * Paste this whole file into main.c in CloudPebble and delete detector.c / detector.h.
 */
#include <pebble.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdio.h>

/* ======================= detector (was detector.h) ======================= */
/*
 * PullGuard detector: pure C, no Pebble dependencies, so it can be unit tested on a PC.
 *
 * Idea: every second the watch summarises 25 accelerometer samples into 5 numbers
 * (a "feature"). During training you label features as PULLING or NOT pulling.
 * While monitoring, each new feature is compared with the stored examples
 * (k-nearest-neighbour), so the watch learns YOUR pose and YOUR finger micro-motion.
 */
#ifndef DETECTOR_H
#define DETECTOR_H

#include <stdint.h>
#include <stdbool.h>

#define DET_WINDOW_MAX     32   /* max samples per window */
#define DET_NUM_FEATURES   5

/* Training is organised in "action" slots. Slots 0..DET_N_PULL-1 are PULLING actions,
 * the following DET_N_NOT slots are NOT-pulling actions (things to ignore).
 * Each slot keeps its own examples (newest DET_SLOT_CAP, oldest replaced). */
#define DET_N_PULL         6
#define DET_N_NOT          6
#define DET_N_SLOTS        (DET_N_PULL + DET_N_NOT)
#define DET_SLOT_CAP       24   /* 24 * 10 bytes = 240 bytes = one Pebble persist value */
#define DET_K              5    /* neighbours that vote */

/* A gravity reading with |z| above this (milli-g) means the watch face is nearly
 * horizontal: flat on a desk, not in a "hand by face" pose. Always treated as NOT. */
#define DET_FLAT_Z_MG      900

/* Bounds for the automatic "too unlike anything I was trained on" cutoff (squared, x64 units). */
#define DET_MIN_REJECT     (64 * 4)
#define DET_MAX_REJECT     (64 * 40)

/*
 * Features (all int16):
 *   v[0..2]  mean x, y, z in milli-g      -> tilt / pose of the forearm
 *   v[3]     "fine motion": mean absolute change between consecutive samples,
 *            log-compressed. Tiny finger / tremor / pulse vibration lives here.
 *            A watch lying on a desk sits at the sensor noise floor, a worn
 *            watch sits clearly above it.
 *   v[4]     "gross motion": mean absolute deviation from the window mean, log-compressed.
 */
typedef struct {
    int16_t v[DET_NUM_FEATURES];
} DetFeature;

typedef struct {
    DetFeature s[DET_SLOT_CAP];
    uint8_t count;
    uint8_t next;         /* ring-buffer write position */
    uint32_t reject;      /* PULL slots: "too far from this action" cutoff, set by det_model_refresh */
} DetSlot;

typedef struct {
    DetSlot slot[DET_N_SLOTS];
} DetModel;

typedef struct {
    int pull_percent;        /* share of the k neighbours that are PULL, 0..100 */
    uint32_t nearest_pull;   /* scaled distance to closest PULL example */
    uint32_t nearest_not;    /* scaled distance to closest NOT example */
    int pull_slot;           /* pulling action of the closest PULL example, -1 if none */
    int not_slot;            /* slot of the closest NOT example, -1 if none */
} DetResult;

/* Leave-one-out self test over the stored examples, per slot. */
typedef struct {
    int total[DET_N_SLOTS];  /* examples in the slot */
    int ok[DET_N_SLOTS];     /* how many were classified correctly when left out */
} DetStats;

static inline bool det_slot_is_pull(int slot) { return slot >= 0 && slot < DET_N_PULL; }

/* Build a feature from n samples (4..DET_WINDOW_MAX). Returns false on bad input. */
bool det_extract(const int16_t *x, const int16_t *y, const int16_t *z, int n, DetFeature *out);

/* True when the watch face is nearly horizontal (resting on a desk). */
bool det_is_flat(const DetFeature *f);

void det_model_init(DetModel *m);
void det_model_clear(DetModel *m);                          /* erase every slot */
void det_slot_clear(DetModel *m, int slot);                 /* erase one action */
void det_model_add(DetModel *m, int slot, const DetFeature *f);

int det_pull_count(const DetModel *m);                      /* total pulling examples */
int det_not_count(const DetModel *m);                       /* total not-pulling examples */
int det_pull_slots_used(const DetModel *m);
int det_not_slots_used(const DetModel *m);

/* Percentage (0..100) of a slot / of everything that passed the self-test. 0 if empty. */
int det_stats_slot_percent(const DetStats *s, int slot);
int det_stats_overall_percent(const DetStats *s);

/* Recompute the per-action reject thresholds and the leave-one-out self test. Call after any change. */
void det_model_refresh(DetModel *m, DetStats *stats);

/* true = looks like pulling. Fills *r if non-NULL. */
bool det_classify(const DetModel *m, const DetFeature *f, DetResult *r);

/* Exposed for tests. ~16*log2(1+v). */
int16_t det_log16(int32_t v);

/* ---------- duty-cycled monitoring logic ---------- */

/* A single missed check inside a pulling run is forgiven (sparse sampling is noisy). */
#define DET_MISS_TOLERANCE 1

typedef struct {
    bool active;     /* a pulling run is in progress */
    int run_secs;    /* seconds since the run's first positive check */
    int misses;      /* consecutive negative checks inside the run */
    int level;       /* number of alerts fired in this run */
} DetRun;

void det_run_reset(DetRun *r);

/* One burst of sensing produced pull_windows "pulling" one-second windows out of valid_windows.
 * A burst counts as pulling when a strict majority of its windows do. */
bool det_burst_is_pull(int pull_windows, int valid_windows);

/* Feed the result of one check. cycle_secs = time between checks, dwell_secs = how long the pose
 * must persist. Returns 0 for no alert, otherwise the escalation level (1, 2, 3, ...). */
int det_run_update(DetRun *r, bool pull, int cycle_secs, int dwell_secs);

/* True while the run has lasted long enough that the current state is "alerting". */
bool det_run_alerting(const DetRun *r, int dwell_secs);

/* ---------- number picker used by the settings screens ---------- */

/* One Up (dir=+1) or Down (dir=-1) step on a value in seconds. hold_ticks = how long the button has
 * been held (0 for the first press). Step grows while held: 1 -> 5 -> 10, and larger steps snap to
 * multiples of the step so the value lands on tidy numbers. Result is clamped to [lo, hi]. */
int det_adjust(int value, int dir, int hold_ticks, int lo, int hi);

#endif


/* ======================= detector (was detector.c) ======================= */
#include <string.h>

static int32_t iabs32(int32_t v) { return v < 0 ? -v : v; }

/* ~16 * log2(1 + v) using integer maths (linear interpolation inside each octave). */
int16_t det_log16(int32_t v) {
    uint32_t u = (v < 0 ? 0u : (uint32_t)v) + 1u;
    int e = 0;
    uint32_t t = u;
    while (t > 1u) { t >>= 1; e++; }
    uint32_t frac = ((u - (1u << e)) * 16u) >> e;
    return (int16_t)(e * 16 + (int)frac);
}

bool det_extract(const int16_t *x, const int16_t *y, const int16_t *z, int n, DetFeature *out) {
    if (!x || !y || !z || !out || n < 4 || n > DET_WINDOW_MAX) return false;

    int32_t sx = 0, sy = 0, sz = 0;
    for (int i = 0; i < n; i++) { sx += x[i]; sy += y[i]; sz += z[i]; }
    int32_t mx = sx / n, my = sy / n, mz = sz / n;

    int32_t fine = 0, gross = 0;
    for (int i = 0; i < n; i++) {
        gross += iabs32(x[i] - mx) + iabs32(y[i] - my) + iabs32(z[i] - mz);
        if (i > 0) {
            fine += iabs32(x[i] - x[i - 1]) + iabs32(y[i] - y[i - 1]) + iabs32(z[i] - z[i - 1]);
        }
    }
    /* keep 1/16 mg resolution so the sensor noise floor is visible */
    int32_t fine16  = (fine * 16) / (n - 1);
    int32_t gross16 = (gross * 16) / n;

    out->v[0] = (int16_t)mx;
    out->v[1] = (int16_t)my;
    out->v[2] = (int16_t)mz;
    out->v[3] = det_log16(fine16);
    out->v[4] = det_log16(gross16);
    return true;
}

bool det_is_flat(const DetFeature *f) {
    return iabs32(f->v[2]) > DET_FLAT_Z_MG;
}

/* Scaled squared distance. 64 == "one unit" of difference.
 * Tilt unit: 200 mg (~11 degrees). Motion unit: 20 log-steps (~2.4x change in motion). */
static uint32_t feature_dist(const DetFeature *a, const DetFeature *b) {
    int32_t t = 0, m = 0;
    for (int i = 0; i < 3; i++) { int32_t d = a->v[i] - b->v[i]; t += d * d; }
    for (int i = 3; i < DET_NUM_FEATURES; i++) { int32_t d = a->v[i] - b->v[i]; m += d * d; }
    return (uint32_t)((t * 64) / (200 * 200) + (m * 64) / (20 * 20));
}

void det_model_init(DetModel *m) {
    memset(m, 0, sizeof(*m));
    for (int g = 0; g < DET_N_SLOTS; g++) m->slot[g].reject = DET_MAX_REJECT;
}

void det_model_clear(DetModel *m) { det_model_init(m); }

void det_slot_clear(DetModel *m, int slot) {
    if (slot < 0 || slot >= DET_N_SLOTS) return;
    memset(&m->slot[slot], 0, sizeof(DetSlot));
    m->slot[slot].reject = DET_MAX_REJECT;
}

void det_model_add(DetModel *m, int slot, const DetFeature *f) {
    if (slot < 0 || slot >= DET_N_SLOTS) return;
    DetSlot *s = &m->slot[slot];
    s->s[s->next] = *f;
    s->next = (uint8_t)((s->next + 1) % DET_SLOT_CAP);
    if (s->count < DET_SLOT_CAP) s->count++;
}

int det_pull_count(const DetModel *m) {
    int n = 0;
    for (int g = 0; g < DET_N_PULL; g++) n += m->slot[g].count;
    return n;
}
int det_not_count(const DetModel *m) {
    int n = 0;
    for (int g = DET_N_PULL; g < DET_N_SLOTS; g++) n += m->slot[g].count;
    return n;
}
int det_pull_slots_used(const DetModel *m) {
    int n = 0;
    for (int g = 0; g < DET_N_PULL; g++) if (m->slot[g].count) n++;
    return n;
}
int det_not_slots_used(const DetModel *m) {
    int n = 0;
    for (int g = DET_N_PULL; g < DET_N_SLOTS; g++) if (m->slot[g].count) n++;
    return n;
}

/* kNN over ALL examples of ALL actions, optionally skipping one stored example (leave-one-out). */
static bool classify_ex(const DetModel *m, const DetFeature *f, int ex_slot, int ex_idx, DetResult *r) {
    uint32_t kd[DET_K];
    uint8_t kc[DET_K];               /* 1 = pulling example, 0 = not */
    int kn = 0;
    uint32_t np = UINT32_MAX, nn = UINT32_MAX;
    int np_slot = -1, nn_slot = -1;

    for (int g = 0; g < DET_N_SLOTS; g++) {
        const DetSlot *s = &m->slot[g];
        bool is_pull = det_slot_is_pull(g);
        for (int i = 0; i < s->count; i++) {
            if (g == ex_slot && i == ex_idx) continue;
            uint32_t d = feature_dist(f, &s->s[i]);
            if (is_pull) { if (d < np) { np = d; np_slot = g; } }
            else         { if (d < nn) { nn = d; nn_slot = g; } }

            if (kn < DET_K || d < kd[kn - 1]) {
                int j = (kn < DET_K) ? kn : DET_K - 1;
                while (j > 0 && kd[j - 1] > d) { kd[j] = kd[j - 1]; kc[j] = kc[j - 1]; j--; }
                kd[j] = d;
                kc[j] = is_pull ? 1 : 0;
                if (kn < DET_K) kn++;
            }
        }
    }

    if (r) { r->nearest_pull = np; r->nearest_not = nn; r->pull_slot = np_slot; r->not_slot = nn_slot; r->pull_percent = 0; }
    if (np_slot < 0 || kn == 0) return false;   /* no pulling examples at all */

    int votes = 0;
    for (int i = 0; i < kn; i++) votes += kc[i];
    if (r) r->pull_percent = (votes * 100) / kn;

    /* majority of neighbours say pulling AND it is close enough to the closest pulling action */
    return (votes * 2 > kn) && (np <= m->slot[np_slot].reject);
}

bool det_classify(const DetModel *m, const DetFeature *f, DetResult *r) {
    return classify_ex(m, f, -1, -1, r);
}

int det_stats_slot_percent(const DetStats *s, int slot) {
    if (slot < 0 || slot >= DET_N_SLOTS || s->total[slot] == 0) return 0;
    return (s->ok[slot] * 100) / s->total[slot];
}

int det_stats_overall_percent(const DetStats *s) {
    int t = 0, o = 0;
    for (int g = 0; g < DET_N_SLOTS; g++) { t += s->total[g]; o += s->ok[g]; }
    return t ? (o * 100) / t : 0;
}

void det_model_refresh(DetModel *m, DetStats *stats) {
    /* 1. per-action reject threshold: twice the largest "nearest other example of the SAME action" distance,
     *    so a tight action gets a tight cutoff and a varied action gets a looser one. */
    for (int g = 0; g < DET_N_SLOTS; g++) {
        DetSlot *s = &m->slot[g];
        s->reject = DET_MAX_REJECT;
        if (!det_slot_is_pull(g) || s->count < 2) continue;
        uint32_t worst = 0;
        for (int i = 0; i < s->count; i++) {
            uint32_t best = UINT32_MAX;
            for (int j = 0; j < s->count; j++) {
                if (j == i) continue;
                uint32_t d = feature_dist(&s->s[i], &s->s[j]);
                if (d < best) best = d;
            }
            if (best != UINT32_MAX && best > worst) worst = best;
        }
        uint32_t rj = worst * 2u;
        if (rj < DET_MIN_REJECT) rj = DET_MIN_REJECT;
        if (rj > DET_MAX_REJECT) rj = DET_MAX_REJECT;
        s->reject = rj;
    }

    /* 2. leave-one-out self test, per slot */
    if (!stats) return;
    memset(stats, 0, sizeof(*stats));
    for (int g = 0; g < DET_N_SLOTS; g++) {
        for (int i = 0; i < m->slot[g].count; i++) {
            bool pred = classify_ex(m, &m->slot[g].s[i], g, i, NULL);
            stats->total[g]++;
            if (pred == det_slot_is_pull(g)) stats->ok[g]++;
        }
    }
}

/* ---------- duty-cycled monitoring logic ---------- */

void det_run_reset(DetRun *r) { memset(r, 0, sizeof(*r)); }

bool det_burst_is_pull(int pull_windows, int valid_windows) {
    return valid_windows > 0 && pull_windows * 2 > valid_windows;
}

int det_run_update(DetRun *r, bool pull, int cycle_secs, int dwell_secs) {
    if (!r->active) {
        if (pull) { r->active = true; r->run_secs = 0; r->misses = 0; r->level = 0; }
        return 0;
    }
    r->run_secs += cycle_secs;
    if (!pull) {
        if (++r->misses > DET_MISS_TOLERANCE) det_run_reset(r);
        return 0;
    }
    r->misses = 0;
    if (r->run_secs >= dwell_secs) return ++r->level;
    return 0;
}

bool det_run_alerting(const DetRun *r, int dwell_secs) {
    return r->active && r->misses == 0 && r->run_secs >= dwell_secs;
}

int det_adjust(int value, int dir, int hold_ticks, int lo, int hi) {
    int step = hold_ticks < 8 ? 1 : (hold_ticks < 20 ? 5 : 10);
    int v;
    if (step == 1)   v = value + (dir > 0 ? 1 : -1);
    else if (dir > 0) v = ((value / step) + 1) * step;
    else              v = ((value - 1) / step) * step;
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    return v;
}


/* ======================= app (was main.c) ======================= */
/*
 * PullGuard for the original Pebble / Pebble Steel (aplite).
 *
 * Training is organised as ACTIONS: up to 6 PULLING actions and 6 NOT-pulling actions (things to ignore),
 * each trained, scored and erased separately. Monitoring is duty-cycled to save battery:
 *   every CHECK interval -> accelerometer on for a SAMPLE burst -> each second is matched against all trained
 *   actions -> sensor off until the next check. If consecutive checks keep saying "pulling" for the ALERT time,
 *   the watch vibrates, escalating while you keep going.
 * The three timings are set in seconds with Up/Down (hold to go faster). Detection lives in detector.c.
 */
#include <stdio.h>
#include <string.h>

/* ---------- configuration ---------- */
#define SAMPLE_RATE        ACCEL_SAMPLING_25HZ
#define WINDOW_SAMPLES     25      /* one feature per second */
#define TRAIN_COUNTDOWN    5       /* seconds to get into position */
#define TRAIN_SECONDS      20      /* seconds recorded per training run */
#define MIN_PULL_SAMPLES   8       /* minimum pulling examples (all actions together) to start monitoring */

/* adjustable settings, in seconds */
#define INTERVAL_MIN 1
#define INTERVAL_MAX 600
#define INTERVAL_DEF 10
#define BURST_MIN    1
#define BURST_MAX    30
#define BURST_DEF    5
#define DWELL_MIN    5
#define DWELL_MAX    600
#define DWELL_DEF    30
#define HOLD_DELAY_MS   400        /* how long a button is held before it starts repeating */
#define HOLD_REPEAT_MS  100

/* persistent storage */
#define PERSIST_META       1
#define PERSIST_SLOT_BASE  100     /* + slot number; one 240-byte value per action */
#define PERSIST_VERSION    3
#define OLD_DATA_KEY       10      /* v1/v2 layout: 10 + cls*3 + chunk */
#define OLD_CHUNK          24
#define OLD_META_V1_SIZE   6

_Static_assert(DET_SLOT_CAP * sizeof(DetFeature) <= 256, "a slot must fit one persist value");
_Static_assert(DET_N_PULL >= 3 && DET_N_NOT >= 3, "migration needs 3 slots per class");

static const uint32_t k_long_segments[] = {250, 100, 250, 100, 500};

typedef struct {
    uint8_t version;
    uint8_t burst_s;
    uint16_t interval_s;
    uint16_t dwell_s;
    uint8_t count[DET_N_SLOTS];
    uint8_t next[DET_N_SLOTS];
} Meta;
_Static_assert(sizeof(Meta) == 6 + 2 * DET_N_SLOTS, "Meta must have no padding");

typedef struct {                   /* v1 / v2 */
    uint8_t version;
    uint8_t count[2];              /* [0] = NOT, [1] = PULL */
    uint8_t next[2];
    uint8_t dwell_idx, interval_idx, burst_idx;   /* v2 only */
} OldMeta;

typedef enum { MODE_MENU, MODE_TRAIN, MODE_MONITOR, MODE_ADJUST } Mode;
typedef enum { PHASE_READY, PHASE_COUNTDOWN, PHASE_RECORD, PHASE_DONE } TrainPhase;
typedef enum { SET_INTERVAL, SET_BURST, SET_DWELL, SET_COUNT } Setting;

/* ---------- state ---------- */
static DetModel s_model;
static DetStats s_stats;
static int s_interval_s = INTERVAL_DEF;
static int s_burst_s = BURST_DEF;
static int s_dwell_s = DWELL_DEF;

static Mode s_mode = MODE_MENU;
static bool s_accel_on;
static AppTimer *s_timer;          /* at most one pending timer */

/* training */
static int s_slot;                 /* action being trained */
static TrainPhase s_train_phase;
static int s_train_left;
static int s_train_got;
static bool s_train_dirty;
static bool s_erase_armed;
static int s_train_win, s_train_skip;      /* diagnostics: windows received / discarded while recording */

/* settings editor */
static Setting s_adj;
static int s_hold_dir, s_hold_ticks;

/* monitoring */
static DetRun s_run;
static bool s_sampling;
static int s_burst_seen, s_burst_valid, s_burst_pull;
static int s_last_valid, s_last_pull;
static int s_gap_secs;
static int s_alerts;
static bool s_paused;
static bool s_inverted;
static DetFeature s_last;
static int s_last_pct;
static int s_last_slot = -1;

/* ---------- UI objects ---------- */
static Window *s_menu_window;
static SimpleMenuLayer *s_menu_layer;
static SimpleMenuItem s_items[7];
static SimpleMenuSection s_sections[1];
static char s_sub_start[32], s_sub_pull[24], s_sub_not[24];
static char s_sub_interval[32], s_sub_burst[24], s_sub_dwell[24], s_sub_clear[28];
static bool s_clear_armed;

static Window *s_slots_window;      /* list of the 6 actions of one class */
static SimpleMenuLayer *s_slots_layer;
static SimpleMenuItem s_slot_items[DET_N_PULL > DET_N_NOT ? DET_N_PULL : DET_N_NOT];
static SimpleMenuSection s_slot_sections[1];
static char s_slot_name[DET_N_PULL > DET_N_NOT ? DET_N_PULL : DET_N_NOT][10];
static char s_slot_sub[DET_N_PULL > DET_N_NOT ? DET_N_PULL : DET_N_NOT][28];
static char s_slot_section_title[24];
static int s_list_base;             /* 0 = pulling actions, DET_N_PULL = not-pulling actions */

static Window *s_info_window;
static TextLayer *s_title, *s_main, *s_detail, *s_footer;
static char s_buf_title[40], s_buf_main[24], s_buf_detail[192], s_buf_footer[40];

/* ================= small helpers ================= */

static void slot_name(char *buf, size_t n, int g) {
    if (det_slot_is_pull(g)) snprintf(buf, n, "Pull %d", g + 1);
    else                     snprintf(buf, n, "Not %d", g - DET_N_PULL + 1);
}

static void fmt_secs(char *buf, size_t n, int s) {
    if (s >= 60) snprintf(buf, n, "%dm %02ds", s / 60, s % 60);
    else         snprintf(buf, n, "%d s", s);
}

/* We track our OWN vibration time instead of trusting AccelData.did_vibrate, which may behave
 * differently on real hardware. A one-second window counts as "shaken" if it overlaps one of our buzzes. */
static uint64_t now_ms(void) {
    time_t sec = 0; uint16_t ms = 0;
    time_ms(&sec, &ms);
    return (uint64_t)sec * 1000u + ms;
}
static uint64_t s_buzz_start, s_buzz_end;
static void note_buzz(uint32_t duration_ms) {
    s_buzz_start = now_ms();
    s_buzz_end = s_buzz_start + duration_ms + 150;
}
static bool window_overlaps_buzz(void) {
    uint64_t n = now_ms();                       /* the window that just arrived covers [n-1000, n] */
    return s_buzz_end > s_buzz_start && n > s_buzz_start && n < s_buzz_end + 1000;
}
static void buzz_short(void)  { note_buzz(200);  vibes_short_pulse(); }
static void buzz_double(void) { note_buzz(400);  vibes_double_pulse(); }

static int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static int *setting_ptr(Setting s) {
    return s == SET_INTERVAL ? &s_interval_s : (s == SET_BURST ? &s_burst_s : &s_dwell_s);
}
static int setting_lo(Setting s) { return s == SET_INTERVAL ? INTERVAL_MIN : (s == SET_BURST ? BURST_MIN : DWELL_MIN); }
static int setting_hi(Setting s) { return s == SET_INTERVAL ? INTERVAL_MAX : (s == SET_BURST ? BURST_MAX : DWELL_MAX); }

static int cycle_secs(void) { return s_interval_s > s_burst_s ? s_interval_s : s_burst_s; }

/* ================= persistence ================= */

static void save_meta(void) {
    Meta meta;
    memset(&meta, 0, sizeof(meta));
    meta.version = PERSIST_VERSION;
    meta.burst_s = (uint8_t)s_burst_s;
    meta.interval_s = (uint16_t)s_interval_s;
    meta.dwell_s = (uint16_t)s_dwell_s;
    for (int g = 0; g < DET_N_SLOTS; g++) { meta.count[g] = s_model.slot[g].count; meta.next[g] = s_model.slot[g].next; }
    persist_write_data(PERSIST_META, &meta, sizeof(meta));
}

static void save_slot(int g) {
    uint32_t key = PERSIST_SLOT_BASE + g;
    if (s_model.slot[g].count > 0) persist_write_data(key, s_model.slot[g].s, sizeof(s_model.slot[g].s));
    else if (persist_exists(key))  persist_delete(key);
}

static void save_all(void) {
    for (int g = 0; g < DET_N_SLOTS; g++) save_slot(g);
    save_meta();
}

/* Bring a v1/v2 install (two pooled classes of up to 72 examples) into the action-slot layout. */
static void migrate_old(const uint8_t *raw, int rd) {
    static const uint8_t old_interval[] = {5, 10, 15, 20, 30, 60};
    static const uint8_t old_burst[]    = {2, 3, 5, 8, 10};
    static const uint8_t old_dwell[]    = {10, 20, 30, 45, 60, 90};
    OldMeta om;
    memset(&om, 0, sizeof(om));
    memcpy(&om, raw, rd < (int)sizeof(om) ? (size_t)rd : sizeof(om));

    for (int cls = 0; cls < 2; cls++) {
        for (int ch = 0; ch < 3; ch++) {
            uint32_t key = OLD_DATA_KEY + cls * 3 + ch;
            int g = (cls == 1 ? 0 : DET_N_PULL) + ch;           /* old PULL -> Pull 1..3, old NOT -> Not 1..3 */
            int n = clampi((int)om.count[cls] - ch * OLD_CHUNK, 0, OLD_CHUNK);
            if (n > 0 && persist_exists(key)) {
                persist_read_data(key, s_model.slot[g].s, OLD_CHUNK * sizeof(DetFeature));
                s_model.slot[g].count = (uint8_t)n;
                s_model.slot[g].next = (uint8_t)(n % DET_SLOT_CAP);
            }
            if (persist_exists(key)) persist_delete(key);
        }
    }
    if (om.version == 2) {
        if (om.interval_idx < sizeof(old_interval)) s_interval_s = old_interval[om.interval_idx];
        if (om.burst_idx    < sizeof(old_burst))    s_burst_s    = old_burst[om.burst_idx];
        if (om.dwell_idx    < sizeof(old_dwell))    s_dwell_s    = old_dwell[om.dwell_idx];
    }
    save_all();
}

static void load_all(void) {
    det_model_init(&s_model);
    s_interval_s = INTERVAL_DEF; s_burst_s = BURST_DEF; s_dwell_s = DWELL_DEF;

    uint8_t raw[sizeof(Meta)];
    memset(raw, 0, sizeof(raw));
    int rd = persist_read_data(PERSIST_META, raw, sizeof(raw));
    if (rd >= (int)sizeof(Meta) && raw[0] == PERSIST_VERSION) {
        Meta meta;
        memcpy(&meta, raw, sizeof(meta));
        for (int g = 0; g < DET_N_SLOTS; g++) {
            uint32_t key = PERSIST_SLOT_BASE + g;
            DetSlot *s = &s_model.slot[g];
            if (meta.count[g] > 0 && persist_exists(key)) {
                persist_read_data(key, s->s, sizeof(s->s));
                s->count = meta.count[g] > DET_SLOT_CAP ? DET_SLOT_CAP : meta.count[g];
                s->next = meta.next[g] >= DET_SLOT_CAP ? 0 : meta.next[g];
            }
        }
        s_interval_s = clampi(meta.interval_s, INTERVAL_MIN, INTERVAL_MAX);
        s_burst_s    = clampi(meta.burst_s,    BURST_MIN,    BURST_MAX);
        s_dwell_s    = clampi(meta.dwell_s,    DWELL_MIN,    DWELL_MAX);
    } else if (rd >= OLD_META_V1_SIZE && (raw[0] == 1 || raw[0] == 2)) {
        migrate_old(raw, rd);
    }
    det_model_refresh(&s_model, &s_stats);
}

/* ================= accelerometer + timer control ================= */

static void accel_handler(AccelData *data, uint32_t n);

static void accel_start(void) {
    if (s_accel_on) return;
    accel_service_set_sampling_rate(SAMPLE_RATE);
    accel_data_service_subscribe(WINDOW_SAMPLES, accel_handler);
    s_accel_on = true;
}

static void accel_stop(void) {
    if (!s_accel_on) return;
    accel_data_service_unsubscribe();
    s_accel_on = false;
}

static void timer_cancel(void) {
    if (s_timer) { app_timer_cancel(s_timer); s_timer = NULL; }
}

/* ================= info window helpers ================= */

static void ui_invert(bool inverted) {
    if (inverted == s_inverted) return;
    s_inverted = inverted;
    GColor bg = inverted ? GColorBlack : GColorWhite;
    GColor fg = inverted ? GColorWhite : GColorBlack;
    window_set_background_color(s_info_window, bg);
    TextLayer *layers[4] = {s_title, s_main, s_detail, s_footer};
    for (int i = 0; i < 4; i++) {
        text_layer_set_background_color(layers[i], bg);
        text_layer_set_text_color(layers[i], fg);
    }
}

static TextLayer *make_text(Layer *root, GRect frame, const char *font_key, GTextAlignment align) {
    TextLayer *t = text_layer_create(frame);
    text_layer_set_font(t, fonts_get_system_font(font_key));
    text_layer_set_text_alignment(t, align);
    text_layer_set_background_color(t, GColorWhite);
    text_layer_set_text_color(t, GColorBlack);
    layer_add_child(root, text_layer_get_layer(t));
    return t;
}

/* ---- training screen ---- */

static void train_ui(void) {
    char name[12];
    slot_name(name, sizeof(name), s_slot);
    const DetSlot *sl = &s_model.slot[s_slot];
    bool pull = det_slot_is_pull(s_slot);
    snprintf(s_buf_title, sizeof(s_buf_title), "%s action: %s", pull ? "Pulling" : "Not-pulling", name);
    text_layer_set_text(s_title, s_buf_title);

    switch (s_train_phase) {
    case PHASE_READY:
        snprintf(s_buf_main, sizeof(s_buf_main), "%d examples", sl->count);
        if (sl->count == 0) {
            snprintf(s_buf_detail, sizeof(s_buf_detail), "%s",
                     pull ? "Empty. Record one of your pulling actions."
                          : "Empty. Record something to IGNORE (typing, reading, watch on desk...).");
        } else {
            snprintf(s_buf_detail, sizeof(s_buf_detail), "Self-test %d%%\nRecording again adds examples\n(newest %d are kept).",
                     det_stats_slot_percent(&s_stats, s_slot), DET_SLOT_CAP);
        }
        snprintf(s_buf_footer, sizeof(s_buf_footer), "%s", s_erase_armed ? "DOWN again = ERASE" : "SEL=record DOWN=erase");
        break;
    case PHASE_COUNTDOWN:
        snprintf(s_buf_main, sizeof(s_buf_main), "READY: %d", s_train_left);
        snprintf(s_buf_detail, sizeof(s_buf_detail), "%s",
                 pull ? "Get into your pulling pose and mimic the pulling."
                      : "Do this action normally. (Watch flat on desk also works.)");
        snprintf(s_buf_footer, sizeof(s_buf_footer), "BACK = cancel");
        break;
    case PHASE_RECORD:
        snprintf(s_buf_main, sizeof(s_buf_main), "HOLD: %ds", s_train_left);
        snprintf(s_buf_detail, sizeof(s_buf_detail), "Recorded %d examples\nwindows %d, skipped %d", s_train_got, s_train_win, s_train_skip);
        snprintf(s_buf_footer, sizeof(s_buf_footer), "Keep going...");
        break;
    case PHASE_DONE:
        snprintf(s_buf_main, sizeof(s_buf_main), "SAVED");
        snprintf(s_buf_detail, sizeof(s_buf_detail), "%s: %d examples\nSelf-test %d%%\nwindows %d, skipped %d",
                 name, sl->count, det_stats_slot_percent(&s_stats, s_slot), s_train_win, s_train_skip);
        snprintf(s_buf_footer, sizeof(s_buf_footer), "%s", s_erase_armed ? "DOWN again = ERASE" : "SEL=more DOWN=erase");
        break;
    }
    text_layer_set_text(s_main, s_buf_main);
    text_layer_set_text(s_detail, s_buf_detail);
    text_layer_set_text(s_footer, s_buf_footer);
}

static void train_enter(void) {
    s_train_phase = PHASE_READY;
    s_train_got = 0;
    s_erase_armed = false;
    train_ui();
}

static void train_begin_recording(void) {
    s_erase_armed = false;
    s_train_phase = PHASE_COUNTDOWN;
    s_train_left = TRAIN_COUNTDOWN;
    s_train_got = 0;
    s_train_win = s_train_skip = 0;
    accel_start();
    train_ui();
}

static void train_finish_cb(void *data) {     /* deferred so we never unsubscribe inside the accel callback */
    s_timer = NULL;
    accel_stop();
}

static void train_step(const DetFeature *f, bool vibrated) {
    switch (s_train_phase) {
    case PHASE_COUNTDOWN:
        if (--s_train_left <= 0) {
            s_train_phase = PHASE_RECORD;
            s_train_left = TRAIN_SECONDS;
            buzz_short();
        }
        break;
    case PHASE_RECORD:
        s_train_win++;
        if (!vibrated) {               /* skip windows shaken by our own buzz */
            det_model_add(&s_model, s_slot, f);
            s_train_got++;
            s_train_dirty = true;
        } else {
            s_train_skip++;
        }
        APP_LOG(APP_LOG_LEVEL_INFO, "train slot=%d win=%d kept=%d skipped=%d f=%d,%d,%d,%d,%d",
                s_slot, s_train_win, s_train_got, s_train_skip, f->v[0], f->v[1], f->v[2], f->v[3], f->v[4]);
        if (--s_train_left <= 0) {
            s_train_phase = PHASE_DONE;
            det_model_refresh(&s_model, &s_stats);
            save_slot(s_slot);
            save_meta();
            s_train_dirty = false;
            buzz_double();
            timer_cancel();
            s_timer = app_timer_register(1, train_finish_cb, NULL);
        }
        break;
    default:
        return;
    }
    train_ui();
}

static void train_erase(void) {
    if (!s_erase_armed) { s_erase_armed = true; train_ui(); return; }
    det_slot_clear(&s_model, s_slot);
    det_model_refresh(&s_model, &s_stats);
    save_slot(s_slot);
    save_meta();
    s_erase_armed = false;
    s_train_phase = PHASE_READY;
    train_ui();
}

/* ---- settings editor (Up/Down pick a number of seconds) ---- */

static const char *const k_setting_name[SET_COUNT] = { "Check every", "Sample for", "Alert after" };
static const char *const k_setting_hint[SET_COUNT] = {
    "Time between checks, start to start.",
    "How long the sensor runs per check.",
    "Pose must last this long before it buzzes."
};

static void adjust_ui(void) {
    char v[16], iv[16], bv[16], dv[16];
    fmt_secs(v, sizeof(v), *setting_ptr(s_adj));
    fmt_secs(iv, sizeof(iv), s_interval_s);
    fmt_secs(bv, sizeof(bv), s_burst_s);
    fmt_secs(dv, sizeof(dv), s_dwell_s);
    int checks = s_dwell_s / cycle_secs() + 1;

    text_layer_set_text(s_title, k_setting_name[s_adj]);
    snprintf(s_buf_main, sizeof(s_buf_main), "%s", v);
    text_layer_set_text(s_main, s_buf_main);
    snprintf(s_buf_detail, sizeof(s_buf_detail), "%s\n\nSample %s every %s,\nalert after %s (~%d checks).%s",
             k_setting_hint[s_adj], bv, iv, dv, checks,
             s_burst_s >= s_interval_s ? "\nSensor always on." : "");
    text_layer_set_text(s_detail, s_buf_detail);
    snprintf(s_buf_footer, sizeof(s_buf_footer), "UP/DOWN change  SEL=ok");
    text_layer_set_text(s_footer, s_buf_footer);
}

static void adjust_apply(int dir, int ticks) {
    int *p = setting_ptr(s_adj);
    *p = det_adjust(*p, dir, ticks, setting_lo(s_adj), setting_hi(s_adj));
    adjust_ui();
}

static void hold_cb(void *data) {
    s_timer = NULL;
    s_hold_ticks++;
    adjust_apply(s_hold_dir, s_hold_ticks);
    s_timer = app_timer_register(HOLD_REPEAT_MS, hold_cb, NULL);
}

static void adjust_press(int dir) {
    timer_cancel();
    s_hold_dir = dir;
    s_hold_ticks = 0;
    adjust_apply(dir, 0);
    s_timer = app_timer_register(HOLD_DELAY_MS, hold_cb, NULL);
}

static void up_press(ClickRecognizerRef ref, void *ctx)   { adjust_press(+1); }
static void down_press(ClickRecognizerRef ref, void *ctx) { adjust_press(-1); }
static void btn_release(ClickRecognizerRef ref, void *ctx) { timer_cancel(); }

/* ---- monitoring (duty-cycled) ---- */

static void monitor_ui(void) {
    bool alerting = !s_paused && det_run_alerting(&s_run, s_dwell_s);
    text_layer_set_text(s_title, "PullGuard");

    if (s_paused) {
        snprintf(s_buf_main, sizeof(s_buf_main), "PAUSED");
    } else if (alerting) {
        snprintf(s_buf_main, sizeof(s_buf_main), "STOP!");
    } else if (s_run.active) {
        snprintf(s_buf_main, sizeof(s_buf_main), "Pose %d/%ds", s_run.run_secs, s_dwell_s);
    } else {
        snprintf(s_buf_main, sizeof(s_buf_main), "Watching");
    }
    text_layer_set_text(s_main, s_buf_main);

    char phase[36];
    if (s_paused)        snprintf(phase, sizeof(phase), "Sensor off");
    else if (s_sampling) snprintf(phase, sizeof(phase), "Sampling %d/%d", s_burst_seen, s_burst_s);
    else                 snprintf(phase, sizeof(phase), "Idle, next check ~%ds", s_gap_secs);

    char last[44];
    if (s_last_valid > 0) snprintf(last, sizeof(last), "Last check: %d/%d pulling", s_last_pull, s_last_valid);
    else                  snprintf(last, sizeof(last), "Last check: --");

    char act[12];
    if (s_last_slot >= 0) slot_name(act, sizeof(act), s_last_slot);
    else                  snprintf(act, sizeof(act), "-");

    /* debug readout: tilt x y z, fine/gross motion (log units), closest pulling action and match % */
    snprintf(s_buf_detail, sizeof(s_buf_detail), "%s\n%s\nx%d y%d z%d\nf%d g%d  %s %d%%",
             phase, last, s_last.v[0], s_last.v[1], s_last.v[2], s_last.v[3], s_last.v[4], act, s_last_pct);
    text_layer_set_text(s_detail, s_buf_detail);

    snprintf(s_buf_footer, sizeof(s_buf_footer), "Alerts %d  SEL=%s",
             s_alerts, s_paused ? "resume" : "pause");
    text_layer_set_text(s_footer, s_buf_footer);

    ui_invert(alerting);
}

static void do_alert(int level) {
    s_alerts++;
    light_enable_interaction();
    if (level == 1) {
        buzz_short();
    } else if (level == 2) {
        buzz_double();
    } else {
        note_buzz(1200);
        VibePattern pat = { .durations = k_long_segments,
                            .num_segments = sizeof(k_long_segments) / sizeof(k_long_segments[0]) };
        vibes_enqueue_custom_pattern(pat);
    }
}

static void burst_begin(void);

static void gap_cb(void *data) {
    s_timer = NULL;
    burst_begin();
}

/* Runs once the last second of a burst has arrived (deferred so we never unsubscribe inside the callback). */
static void burst_end(void) {
    s_last_valid = s_burst_valid;
    s_last_pull = s_burst_pull;

    if (s_burst_valid > 0) {     /* a burst fully shaken by our own buzz says nothing: skip it */
        bool pull = det_burst_is_pull(s_burst_pull, s_burst_valid);
        int level = det_run_update(&s_run, pull, cycle_secs(), s_dwell_s);
        if (level > 0) do_alert(level);
    }

    int gap = s_interval_s - s_burst_s;
    if (gap > 0) {
        accel_stop();                      /* sensor off between checks: this is the battery saving */
        s_gap_secs = gap;
        monitor_ui();
        s_timer = app_timer_register((uint32_t)gap * 1000, gap_cb, NULL);
    } else {
        burst_begin();                     /* burst >= interval: effectively continuous */
    }
}

static void end_cb(void *data) {
    s_timer = NULL;
    burst_end();
}

static void burst_begin(void) {
    s_sampling = true;
    s_burst_seen = s_burst_valid = s_burst_pull = 0;
    accel_start();
    monitor_ui();
}

static void monitor_window(const DetFeature *f, bool vibrated) {
    if (!s_sampling || s_paused) return;
    s_burst_seen++;
    if (!vibrated) {                       /* ignore seconds shaken by the vibration motor */
        DetResult r = {0, 0, 0, -1, -1};
        bool pull = false;
        if (!det_is_flat(f)) pull = det_classify(&s_model, f, &r);
        s_burst_valid++;
        if (pull) s_burst_pull++;
        s_last = *f;
        s_last_pct = r.pull_percent;
        s_last_slot = r.pull_slot;
    }
    if (s_burst_seen >= s_burst_s) {
        s_sampling = false;
        timer_cancel();
        s_timer = app_timer_register(1, end_cb, NULL);
    }
    monitor_ui();
}

static void monitor_start(void) {
    det_run_reset(&s_run);
    s_alerts = 0;
    s_paused = false;
    s_sampling = false;
    s_last_valid = s_last_pull = 0;
    s_gap_secs = 0;
    memset(&s_last, 0, sizeof(s_last));
    s_last_pct = 0;
    s_last_slot = -1;
    burst_begin();
}

static void monitor_set_paused(bool paused) {
    s_paused = paused;
    det_run_reset(&s_run);
    if (paused) {
        timer_cancel();
        accel_stop();
        s_sampling = false;
        monitor_ui();
    } else {
        burst_begin();
    }
}

/* ---- accelerometer + buttons ---- */

static void accel_handler(AccelData *data, uint32_t n) {
    if (n < 4 || n > WINDOW_SAMPLES) return;
    int16_t x[WINDOW_SAMPLES], y[WINDOW_SAMPLES], z[WINDOW_SAMPLES];
    for (uint32_t i = 0; i < n; i++) { x[i] = data[i].x; y[i] = data[i].y; z[i] = data[i].z; }
    bool vibrated = window_overlaps_buzz();     /* deliberately NOT data[i].did_vibrate */
    DetFeature f;
    if (!det_extract(x, y, z, (int)n, &f)) return;

    if (s_mode == MODE_TRAIN) train_step(&f, vibrated);
    else if (s_mode == MODE_MONITOR) monitor_window(&f, vibrated);
}

static void select_click(ClickRecognizerRef ref, void *ctx) {
    if (s_mode == MODE_TRAIN) {
        if (s_train_phase == PHASE_READY || s_train_phase == PHASE_DONE) train_begin_recording();
    } else if (s_mode == MODE_MONITOR) {
        monitor_set_paused(!s_paused);
    } else if (s_mode == MODE_ADJUST) {
        window_stack_pop(true);             /* unload saves the value */
    }
}

static void down_click(ClickRecognizerRef ref, void *ctx) {
    if (s_mode == MODE_TRAIN && (s_train_phase == PHASE_READY || s_train_phase == PHASE_DONE)) train_erase();
}

static void click_config(void *ctx) {
    window_single_click_subscribe(BUTTON_ID_SELECT, select_click);
    if (s_mode == MODE_ADJUST) {
        window_raw_click_subscribe(BUTTON_ID_UP, up_press, btn_release, NULL);
        window_raw_click_subscribe(BUTTON_ID_DOWN, down_press, btn_release, NULL);
    } else if (s_mode == MODE_TRAIN) {
        window_single_click_subscribe(BUTTON_ID_DOWN, down_click);
    }
}

static void info_load(Window *w) {
    Layer *root = window_get_root_layer(w);
    GRect b = layer_get_bounds(root);
    s_inverted = false;
    window_set_background_color(w, GColorWhite);

    const char *detail_font = (s_mode == MODE_TRAIN) ? FONT_KEY_GOTHIC_18 : FONT_KEY_GOTHIC_14;
    const char *main_font = (s_mode == MODE_ADJUST) ? FONT_KEY_GOTHIC_28_BOLD : FONT_KEY_GOTHIC_24_BOLD;
    s_title  = make_text(root, GRect(0, 2, b.size.w, 22), FONT_KEY_GOTHIC_18_BOLD, GTextAlignmentCenter);
    s_main   = make_text(root, GRect(0, 24, b.size.w, 36), main_font, GTextAlignmentCenter);
    s_detail = make_text(root, GRect(4, 62, b.size.w - 8, b.size.h - 62 - 26), detail_font, GTextAlignmentCenter);
    s_footer = make_text(root, GRect(0, b.size.h - 22, b.size.w, 20), FONT_KEY_GOTHIC_14, GTextAlignmentCenter);

    if (s_mode == MODE_TRAIN)        train_enter();
    else if (s_mode == MODE_ADJUST)  adjust_ui();
    else                             monitor_start();   /* starts the first burst (and the accelerometer) itself */
}

static void info_unload(Window *w) {
    timer_cancel();
    accel_stop();
    s_sampling = false;
    if (s_mode == MODE_TRAIN && s_train_dirty) {    /* leaving mid-recording: keep what we have */
        det_model_refresh(&s_model, &s_stats);
        save_slot(s_slot);
        save_meta();
        s_train_dirty = false;
    }
    if (s_mode == MODE_ADJUST) save_meta();         /* settings apply immediately, saved on exit */
    text_layer_destroy(s_title);
    text_layer_destroy(s_main);
    text_layer_destroy(s_detail);
    text_layer_destroy(s_footer);
    s_mode = MODE_MENU;
}

static void push_info(Mode mode, int arg) {
    s_mode = mode;
    if (mode == MODE_TRAIN) s_slot = arg;
    if (mode == MODE_ADJUST) s_adj = (Setting)arg;
    window_stack_push(s_info_window, true);
}

/* ================= action list (one class at a time) ================= */

static void slots_refresh(void) {
    int n = (s_list_base == 0) ? DET_N_PULL : DET_N_NOT;
    for (int i = 0; i < n; i++) {
        int g = s_list_base + i;
        slot_name(s_slot_name[i], sizeof(s_slot_name[i]), g);
        if (s_model.slot[g].count == 0)
            snprintf(s_slot_sub[i], sizeof(s_slot_sub[i]), "empty");
        else
            snprintf(s_slot_sub[i], sizeof(s_slot_sub[i]), "%d ex, self-test %d%%",
                     s_model.slot[g].count, det_stats_slot_percent(&s_stats, g));
    }
    if (s_slots_layer) layer_mark_dirty(simple_menu_layer_get_layer(s_slots_layer));
}

static void slot_select(int index, void *ctx) {
    push_info(MODE_TRAIN, s_list_base + index);
}

static void slots_load(Window *w) {
    Layer *root = window_get_root_layer(w);
    GRect b = layer_get_bounds(root);
    int n = (s_list_base == 0) ? DET_N_PULL : DET_N_NOT;
    slots_refresh();
    for (int i = 0; i < n; i++) {
        s_slot_items[i] = (SimpleMenuItem){ .title = s_slot_name[i], .subtitle = s_slot_sub[i], .callback = slot_select };
    }
    snprintf(s_slot_section_title, sizeof(s_slot_section_title), "%s", s_list_base == 0 ? "Pulling actions" : "Not-pulling actions");
    s_slot_sections[0] = (SimpleMenuSection){ .title = s_slot_section_title, .items = s_slot_items, .num_items = (uint32_t)n };
    s_slots_layer = simple_menu_layer_create(b, w, s_slot_sections, 1, NULL);
    layer_add_child(root, simple_menu_layer_get_layer(s_slots_layer));
}

static void slots_appear(Window *w) { slots_refresh(); }

static void slots_unload(Window *w) {
    simple_menu_layer_destroy(s_slots_layer);
    s_slots_layer = NULL;
}

/* ================= main menu ================= */

static void menu_refresh(void) {
    int pc = det_pull_count(&s_model), nc = det_not_count(&s_model);

    if (pc < MIN_PULL_SAMPLES)  snprintf(s_sub_start, sizeof(s_sub_start), "Train a pulling action");
    else if (nc == 0)           snprintf(s_sub_start, sizeof(s_sub_start), "No NOT data yet!");
    else                        snprintf(s_sub_start, sizeof(s_sub_start), "Self-test %d%%", det_stats_overall_percent(&s_stats));
    snprintf(s_sub_pull, sizeof(s_sub_pull), "%d of %d trained", det_pull_slots_used(&s_model), DET_N_PULL);
    snprintf(s_sub_not,  sizeof(s_sub_not),  "%d of %d trained", det_not_slots_used(&s_model), DET_N_NOT);

    char t[16];
    fmt_secs(t, sizeof(t), s_interval_s);
    if (s_burst_s >= s_interval_s) snprintf(s_sub_interval, sizeof(s_sub_interval), "%s (always on)", t);
    else                           snprintf(s_sub_interval, sizeof(s_sub_interval), "%s", t);
    fmt_secs(s_sub_burst, sizeof(s_sub_burst), s_burst_s);
    fmt_secs(s_sub_dwell, sizeof(s_sub_dwell), s_dwell_s);
    snprintf(s_sub_clear, sizeof(s_sub_clear), "%s", s_clear_armed ? "Press again to confirm" : "Erase every action");
    if (s_menu_layer) layer_mark_dirty(simple_menu_layer_get_layer(s_menu_layer));
}

static void push_slots(int base) {
    s_list_base = base;
    window_stack_push(s_slots_window, true);
}

static void menu_select(int index, void *ctx) {
    if (index != 6) s_clear_armed = false;
    switch (index) {
    case 0:
        if (det_pull_count(&s_model) >= MIN_PULL_SAMPLES) push_info(MODE_MONITOR, 0);
        else vibes_short_pulse();
        break;
    case 1: push_slots(0); break;
    case 2: push_slots(DET_N_PULL); break;
    case 3: push_info(MODE_ADJUST, SET_INTERVAL); break;
    case 4: push_info(MODE_ADJUST, SET_BURST);    break;
    case 5: push_info(MODE_ADJUST, SET_DWELL);    break;
    case 6:
        if (!s_clear_armed) {
            s_clear_armed = true;
        } else {
            det_model_clear(&s_model);
            det_model_refresh(&s_model, &s_stats);
            save_all();
            s_clear_armed = false;
        }
        break;
    }
    menu_refresh();
}

static void menu_load(Window *w) {
    Layer *root = window_get_root_layer(w);
    GRect b = layer_get_bounds(root);

    s_items[0] = (SimpleMenuItem){ .title = "Start monitoring",   .subtitle = s_sub_start,    .callback = menu_select };
    s_items[1] = (SimpleMenuItem){ .title = "Pulling actions",    .subtitle = s_sub_pull,     .callback = menu_select };
    s_items[2] = (SimpleMenuItem){ .title = "Not-pulling actions",.subtitle = s_sub_not,      .callback = menu_select };
    s_items[3] = (SimpleMenuItem){ .title = "Check every",        .subtitle = s_sub_interval, .callback = menu_select };
    s_items[4] = (SimpleMenuItem){ .title = "Sample for",         .subtitle = s_sub_burst,    .callback = menu_select };
    s_items[5] = (SimpleMenuItem){ .title = "Alert after",        .subtitle = s_sub_dwell,    .callback = menu_select };
    s_items[6] = (SimpleMenuItem){ .title = "Clear ALL training", .subtitle = s_sub_clear,    .callback = menu_select };
    s_sections[0] = (SimpleMenuSection){ .title = "PullGuard", .items = s_items, .num_items = 7 };

    menu_refresh();
    s_menu_layer = simple_menu_layer_create(b, w, s_sections, 1, NULL);
    layer_add_child(root, simple_menu_layer_get_layer(s_menu_layer));
}

static void menu_appear(Window *w) {
    s_clear_armed = false;
    menu_refresh();
}

static void menu_unload(Window *w) {
    simple_menu_layer_destroy(s_menu_layer);
    s_menu_layer = NULL;
}

/* ================= app lifecycle ================= */

static void init(void) {
    load_all();

    s_info_window = window_create();
    window_set_click_config_provider(s_info_window, click_config);
    window_set_window_handlers(s_info_window, (WindowHandlers){ .load = info_load, .unload = info_unload });

    s_slots_window = window_create();
    window_set_window_handlers(s_slots_window,
        (WindowHandlers){ .load = slots_load, .appear = slots_appear, .unload = slots_unload });

    s_menu_window = window_create();
    window_set_window_handlers(s_menu_window,
        (WindowHandlers){ .load = menu_load, .appear = menu_appear, .unload = menu_unload });
    window_stack_push(s_menu_window, true);
}

static void deinit(void) {
    window_destroy(s_info_window);
    window_destroy(s_slots_window);
    window_destroy(s_menu_window);
}

int main(void) {
    init();
    app_event_loop();
    deinit();
    return 0;
}