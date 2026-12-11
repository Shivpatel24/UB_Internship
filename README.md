# Sim-to-Real Autonomous Robo-Taxi on Quanser QCar 2

**Summer Research Internship 2026** · Institute for Sustainable Transportation and Logistics, University at Buffalo
**Advisor:** Prof. Ziqi Song

This repository contains a full-stack autonomy pipeline for a **shared autonomous vehicle (robo-taxi)** built on the **Quanser QCar 2**. The system was first developed and tested in the **QLabs virtual digital twin** and then deployed on the **physical QCar 2**.

The car runs a complete taxi mission on its own: it drives to a waiting passenger, picks them up, drops them off at their destination and returns to the taxi hub, following the shortest path between randomly generated pick-up and drop-off points.

---

## Repository Structure

```
UB_Internship/
├── Virtual_Environment_Qcar2/   # Simulation: QLabs digital twin of the QCar 2 and test track
└── real_setup/                  # Deployment: code for the physical QCar 2
```

| Folder | Description |
|---|---|
| `Virtual_Environment_Qcar2/` | Autonomy stack developed and validated in the Quanser **QLabs** simulator: map setup, localization, path planning, control and taxi-mission logic. |
| `real_setup/` | The same pipeline adapted for the **physical QCar 2**, including real sensor interfaces, calibration and hardware-specific tuning. |

---

## System Overview

```
 Sensors (2D LiDAR, IMU, RGB-D camera)
            │
            ▼
 ┌───────────────────────┐     ┌─────────────────────────┐
 │  Cartographer 2D SLAM │     │  YOLO Perception        │
 │  Mapping/Localization │     │  Traffic lights, signs, │
 └───────────┬───────────┘     │  passengers             │
             │                 └────────────┬────────────┘
             ▼                              ▼
 ┌──────────────────────────────────────────────────────┐
 │  Finite-State Machine (Taxi Mission Logic)            │
 │  Idle → To Pick-up → Pick-up → To Drop-off →          │
 │  Drop-off → Return to Hub                             │
 └───────────────────────────┬──────────────────────────┘
                             ▼
 ┌──────────────────────────────────────────────────────┐
 │  Shortest-Path Planning + Stanley Path Tracking       │
 │  + 360° LiDAR Cross-Traffic Gating at Intersections   │
 └───────────────────────────┬──────────────────────────┘
                             ▼
                 Steering & Throttle Commands
```

## Key Features

- **Mapping and localization:** Cartographer 2D SLAM fusing 2D LiDAR, IMU and RGB-D depth data for real-time mapping and localization.
- **Perception:** Real-time **YOLO** detection of traffic lights, traffic signs and passengers, integrated into a **500 Hz** control loop.
- **Intersection safety:** A 360° LiDAR cross-traffic gating algorithm that holds the car at intersections until the path is clear.
- **Path tracking:** A **Stanley controller** follows the planned shortest path between waypoints.
- **Mission logic:** A **finite-state machine** handles the ride-hailing cycle: dispatch, pick-up, drop-off, obstacle handling and return to the hub.
- **Sim-to-real:** The pipeline was validated in the QLabs digital twin before it was moved to the physical car.

---

## Demo Videos

| Setup | Video |
|---|---|
| Virtual Environment (QLabs) | [Watch demo](https://drive.google.com/file/d/1lSkhjXFYRyL_1IVbvv1izH7qOtZQICJV/view?usp=sharing) |
| Physical QCar 2 | [Watch demo](https://drive.google.com/file/d/1HEb_FcQUs3xl22UUIZHAGvlAQQFfpb4z/view?usp=sharing) |

## Acknowledgements
This work was carried out during a summer research internship at the Institute for Sustainable Transportation and Logistics, University at Buffalo, under the guidance of **Prof. Ziqi Song**. Thanks to Quanser for the QCar 2 platform and the QLabs simulation environment.

## Author
**Shiv Patel** · [GitHub @Shivpatel24](https://github.com/Shivpatel24)
