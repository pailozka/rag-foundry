# Helios S400 Optical Spectrometer — Thermal Stability Report

**Document Date:** 2026-03-14  
**Status:** Approved

## Executive Summary

The Helios S400 benchtop optical spectrometer was evaluated across ambient chamber temperatures from 18.0 °C to 45.0 °C over a 72-hour continuous burn-in run. Wavelength drift remained within ±0.04 nm across the full UV-Vis range when the active Peltier stage maintained the detector housing at 42.5 °C.

## Thermal Operating Envelope

### Detector Stage Regulation

Under steady-state operation, the TEC controller holds the CMOS array at 42.5 °C with a settling latency of 0.15 ms per trigger frame. Exceeding 48.0 °C at the heatsink manifold triggers automatic shutter protection and logs thermal warning `0xB4`.

### Calibration Drift Measurements

Reference mercury-argon lamp peaks were sampled every 15 minutes. Baseline dark current stabilized at 12.8 nM equivalent stray-light floor after 20 minutes of warm-up, with signal-to-noise ratio exceeding 4200:1 at 500 ms integration.

## Conclusions

1. Nominal detector setpoint is 42.5 °C.
2. Minimum recommended warm-up window prior to quantitative runs is 20 minutes.
3. Frame trigger integration delay is 0.15 ms under firmware v3.2.
