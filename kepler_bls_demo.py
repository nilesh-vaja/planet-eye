# Kepler star KIC 6922244: find the repeating transit dips with BLS
# (from manualplanetdetecion1.ipynb, my manual detection notebook; run it in Jupyter to see the plots)


import lightkurve as lk
import numpy as np 
from lightkurve import search_targetpixelfile

# load the star image (target pixel file) from the Kepler telescope
px = search_targetpixelfile('KIC 6922244', author ="kepler" , cadence ="long" , quarter = 4).download()
px.plot(frame = 42)

# convert the star image to a light curve
lc = px.to_lightcurve(aperture_mask=px.pipeline_mask)
lc.plot()

fc = lc.flatten()
fc.plot()

# search periods from 1 to 5 days with BLS to find the repeating dip
period = np.linspace(1 ,5 ,10000)
b = lc.to_periodogram(method = 'bls', period = period  , frequency_factor = 500)
b.plot()
pxp = b.period_at_max_power
pxt = b.transit_time_at_max_power
pxd = b.duration_at_max_power

ax = lc.fold(period=pxp,epoch_time=pxt).scatter()
ax.set_xlim(-3,3)
