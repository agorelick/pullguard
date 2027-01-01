# PullGuard

A watch app for the original Pebble / Pebble Steel that learns what your hair-pulling looks like and buzzes your wrist to interrupt it. Everything runs on the watch. No phone app, no cloud, no account.

> **Status:** hobby project. The logic is tested in simulation and the training/monitoring screens have been run on a real Pebble Steel, but detection accuracy in daily life is not validated, and the background mode has not been confirmed on hardware. It is a self-awareness aid, not a medical device or a treatment.

---

## Why it can be helpful

Trichotillomania (and other body-focused repetitive behaviours) is often partly *automatic*: the hand is already at the face before you notice. A common part of behavioural treatment is **awareness training**, which means catching the behaviour earlier, and a gentle physical cue at the moment it starts can help with that.

PullGuard gives you that cue from a watch you may already own:

- **Personalised.** You train it on *your* pulling posture (for example elbow on desk, forearm up, fingers at the beard) instead of a generic guess.
- **Tells similar things apart.** You can also teach it what *not* to react to: typing, reading, resting your chin, the watch lying on a desk.
- **Patient.** It only buzzes when the pose keeps going for a while (30 seconds by default), so brief touches don't trigger it.
- **Private.** Motion data never leaves the watch.
- **Easy on the battery.** It samples in short bursts (5 s out of every 10 s by default), and can stop itself after a set time.

It is meant to sit alongside whatever support you already use (therapist, habit reversal training, other tools). Commercial alternatives exist (for example HabitAware's Keen bracelet) if you want a polished, clinically oriented product.

---

## What you need

- An original Pebble or Pebble Steel (it also builds for basalt and diorite platforms). The accelerometer is all it uses. It may work on newer Pebble versions but I have not tested it (if you confirm it works please let me know!)
  
---

## How to use it

### 1. Teach it (do this first)

PullGuard learns from **actions**. There are 6 *pulling* slots (Pull 1-6) and 6 *not-pulling* slots (Not 1-6).

1. Open **Pulling actions** and choose **Pull 1**.
2. Press **Select**. After a 5-second countdown, mimic your pulling for 20 seconds, holding your usual pose and doing the motion.
3. Repeat for other pulling variations in Pull 2, 3, and so on.
4. Open **Not-pulling actions** and record things to ignore: typing, reading, hand resting still, watch flat on the desk, and so on. Aim for a few different ones.

Tips:
- Record each action more than once if it varies. Each slot keeps its newest 24 one-second examples.
- The slot screen shows a **self-test %** (how well the examples separate from the others). Low numbers usually mean two actions look too alike, or an action is too inconsistent.
- **Down, Down** on a slot erases it. **Clear ALL training** wipes everything (asks twice).
- You need at least 8 pulling examples before monitoring will start.

### 2. Turn monitoring on

| Menu item | What it does |
|---|---|
| **On - no limit** | Runs in the background until you switch it off. |
| **On - timed** | Runs in the background and stops by itself after the **Timed length** (default 12 h). |
| **Off** | Stops background monitoring. |
| **Live monitor** | Same detection, but with a live screen (status, last result, closest action). Select pauses/resumes. Good for checking that it works. |

The active option shows **ACTIVE** in its subtitle, with time left and alert count for timed runs. Picking the other "On" option while it is running only changes the time limit.

Background monitoring lets you use the watch normally (watchfaces, other apps). When it alerts, PullGuard briefly takes over the screen with **STOP!**, buzzes, and closes itself after about 6 seconds. Press **Back** to dismiss it sooner.

### 3. Adjust it

All of these use **Up/Down** to change the number of seconds (hold to go faster), and **Select** to confirm.

| Setting | Default | Range | Meaning |
|---|---|---|---|
| **Check every** | 10 s | 1-600 s | Time between checks (start to start). |
| **Sample for** | 5 s | 1-30 s | How long the sensor runs in each check. |
| **Alert after** | 30 s | 5-600 s | How long a pulling pose must continue before it buzzes. |
| **Timed length** | 12 h | 1-24 h | Length of an "On - timed" run, in whole hours. |

Background runs read the settings when they start. Change settings first, then switch it on. (Only the on/timed choice can be changed while running.)

### 4. What the buzzes mean

Once the pose has lasted long enough you get a **short** buzz. If it continues, each following check escalates: **double** buzz, then a **long** pattern. Three quick taps with "Monitoring off" means a timed run has finished.

---

## How it works

### Overview

```
accelerometer (25 readings/second)
        |
 one-second window  ->  5 numbers ("features")
        |
 compare with your trained examples (k-nearest-neighbour)
        |
 each second: pulling / not pulling
        |
 each check (a burst of seconds): majority vote
        |
 does the pulling keep going long enough?  -> buzz
```

### Features
Each second of accelerometer data is boiled down to five numbers:

1. **Tilt X, Y, Z** (average gravity direction). This is the *pose* of your forearm and wrist.
2. **Fine motion.** Tiny sample-to-sample changes: finger movement, tremor, pulse. A watch lying on a desk sits at the sensor's noise floor, a worn one is clearly above it.
3. **Gross motion.** Bigger movement, such as typing or reaching.

### Classifier
It uses **k-nearest-neighbour** with k = 5. A new second is compared to all stored examples. It counts as *pulling* only if most of the five closest examples are pulling examples **and** it is close enough to one of your pulling actions. Each action has its own "too far away" cutoff, based on how tightly you recorded it. Things unlike anything you trained are treated as not pulling. It is small enough to run on the watch.

Two extra guards:
- **Flat on a desk** (gravity almost straight through the watch face) is always "not pulling".
- **Its own buzz** shakes the sensor, so seconds that overlap a vibration are ignored.

### Duty cycling and the alert rule
Between checks the sensor is off, which is where the battery saving comes from. Each check is a burst of one-second windows. The burst counts as "pulling" if more than half of its windows do. A run of pulling checks builds up time, and once it reaches **Alert after**, the watch buzzes. One missed check is forgiven (sparse sampling is noisy); two in a row reset the run. With the defaults the first buzz comes about 35 seconds after pulling starts.

### Foreground app and background worker
Pebble apps can have a second small program, a **background worker**, which keeps running while you use other apps or watchfaces.

- The **foreground app** (`main.c`) has all the menus, training, and the Live monitor.
- The **worker** (`worker.c`) is a UI-less copy of the monitoring loop. It loads your training and settings from storage, samples, classifies, and tracks time.
- Workers on Pebble **cannot vibrate** or show anything. So when the worker detects pulling, it saves a request, sends a message, and launches the foreground app, which does the buzz and shows STOP!. Timed runs end the same way: the app buzzes three taps and removes the idle worker.
- The app and worker share data through Pebble persistent storage. Only one worker can run at a time on a Pebble, and it gets about 10.5 kB of memory (this one uses roughly 3 kB for the model).
- Opening a training screen or the Live monitor stops the background worker, so training isn't buzzed and there are never two monitors.

### Storage
Each action slot is one 240-byte persistent value (24 examples x 10 bytes). All 12 slots full use about 2.9 kB of the watch's 4 kB app storage. Settings are stored alongside. Older layouts (v1, v2) are migrated automatically.

---

## Troubleshooting

| Problem | Try |
|---|---|
| "Recorded 0 examples" during training | Update to the latest build. Training screens show "windows N, skipped M" to help diagnose: *windows 0* means no sensor data arrived; *skipped* equal to *windows* means every second was discarded. |
| Menu says "Worker not installed" | The worker file is missing or its target isn't **Background Worker**. Re-add it and rebuild. |
| "Confirm on watch" | Another app's worker is active. Confirm replacing it on the watch. Only one worker can run at a time. |
| "Train a pull first" | Record at least 8 pulling examples (one full 20 s recording is enough). |
| Buzzes when you are not pulling | Record that activity as a **Not** action. Check the Live monitor to see which pulling action it matched. |
| Doesn't buzz when pulling | Record more pulling examples in that exact pose, or lower **Alert after**. Make sure the watch isn't nearly flat. |
| No alert screen appears in background mode | Worker launching the app is the least-tested part. Try the **Live monitor** to confirm detection works, then report what happens. |
| Battery drains quickly | Raise **Check every**, lower **Sample for**, and prefer **On - timed**. |

---

## Limits and caveats

- It detects a **pose plus fine motion** from a wrist accelerometer. It cannot see your fingers, so hair pulling and similar gestures (scratching, adjusting glasses) can look alike. Good "Not" examples matter a lot.
- The watch must be worn snug, on the same wrist and in a similar position as when you trained.
- Accuracy depends entirely on your training. Expect to refine it over a few days.
- Background mode relies on the worker launching the app to buzz. Each alert briefly takes over the screen.
- Not medical advice. If hair pulling is affecting your life, a clinician experienced in habit reversal training or comprehensive behavioural (ComB) therapy can help, and a tool like this works best as a complement.

---
