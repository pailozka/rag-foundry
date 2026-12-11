# Helios S400 — Provisional Optical Gain Calibration Notes

**Document Date:** 2026-05-02  
**Status:** Draft (Pending Metrology Sign-Off)

## Scope

Preliminary bench measurements for the high-sensitivity photodiode amplifier board (rev C) installed on Helios S400 prototype units.

## Preliminary Gain Settings

Increasing preamplifier feedback resistance yields a 2.4x optical gain boost for low-flux fluorescence assays below 5.0 nM. However, rapid step transitions above 85% saturation occasionally emit transient ADC overflow code `ERR-402` during burst acquisition.

## Open Actions

- Verify linearity at 2.4x gain across 12 production units.
- Confirm whether firmware debounce suppresses `ERR-402` without raising integration floor above 0.25 ms.
