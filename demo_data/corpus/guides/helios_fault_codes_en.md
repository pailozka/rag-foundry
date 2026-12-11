# Helios Instruments — Fault & Diagnostic Codes Guide

## Overview

This field service guide documents hardware and firmware fault codes emitted by the Helios S400 optical spectrometer.

## Fault Code Reference

### ERR-402 — ADC Burst Overflow

`ERR-402` indicates that the 16-bit analog-to-digital converter saturated during multi-frame burst capture.

- **Probable cause:** Excessive optical gain or integration time exceeding sample photon flux.
- **Corrective action:** Reduce integration time by 50%, verify preamplifier gain jumper, and re-run dark-frame baseline calibration.

### 0xB4 — Heatsink Manifold Over-Temperature Warning

`0xB4` is logged when the external heatsink manifold exceeds 48.0 °C for more than 10 s.

- **Probable cause:** Blocked rear intake filter or stalled cooling fan.
- **Corrective action:** Inspect rear fan RPM (nominal 3200 RPM), clear dust filter, and allow chassis temperature to drop below 40.0 °C before resuming acquisition.

### FAULT-9A1 — Shutter Interlock Timeout

`FAULT-9A1` triggers when the mechanical reference shutter fails to reach end-stop within 120 ms.

- **Corrective action:** Power-cycle the shutter actuator rail and inspect the optical flag sensor ribbon cable.
