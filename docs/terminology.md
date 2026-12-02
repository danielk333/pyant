# Terminology


`Beam.gain` and `Beam.sph_gain` return linear power gain $G$. For an antenna
with radiation efficiency $\eta$ and directivity $D$, $G = \eta D$. The gain in
decibels is $10 \log_{10} G$.

`Array.signals` returns the two complex Jones components for each channel.
`Array.channel_signals` and `InterpolatedArray.channel_signals` return complex
channel voltages after polarization projection. The phase of
`signals[1] * signals[0].conj()` gives the phase of channel 1 relative to
channel 0.


todo:

- radiated power
- antenna efficiency
- antenna pattern
- array factor
- radar equation
- directive gain
- directivity
- "temperature" ???
- sky temperature
int int (T(k) D(k) / (4 pi))

- noise temperature
- system temperature

