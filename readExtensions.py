# -*- coding: utf-8 -*-
"""
Created on Fri Jun 19 17:33:00 2026

@author: WoojaeButterworth
"""

import numpy as np

class readExtensions():
    
    def __init__(self):
        pass

def readTDT(path=""):
    from tdt import read_block
    data = None
    try:
        data = read_block(path)
    except Exception as e:
        print(f'Error reading TDT data: {e}')
    
    return data

def readNsx(path="", elec_ids="all", start_time_s=0):
    from brpylib import NsxFile
    
    fileOpened = open(path,"rb")
    nsx_file = NsxFile(fileOpened)
    cont_data = nsx_file.getdata(elec_ids, start_time_s)
    nsx_file.close()
    fileOpened.close()
    
    return cont_data

def readRhs(path=""):
    import importrhsutilities
    
    cont_data, isLoaded = importrhsutilities.load_file(path)
    if isLoaded:
        return cont_data

def readCsv(path=""):
    import pandas as pd
    
    data = pd.read_csv(path)
    return data

def readSmr(path="", channels=None):
    from neo.rawio import Spike2RawIO

    r = Spike2RawIO(filename=path, try_signal_grouping=False)
    r.parse_header()
    sig = r.header['signal_channels']

    if channels is None:
        channels = [i + 1 for i in range(len(sig))]

    n = int(r.get_signal_size(0, 0, stream_index=channels[0] - 1))
    data = np.empty((len(channels), n), np.float32)
    sampling_rate = float(r.get_signal_sampling_rate(stream_index=channels[0] - 1))

    for j, c in enumerate(channels):
        gain = float(sig[c - 1]['gain'])
        buf = np.empty(n, np.float32)
        for a in range(0, n, 2_000_000):
            b = min(a + 2_000_000, n)
            buf[a:b] = r.get_analogsignal_chunk(0, 0, a, b, stream_index=c - 1).ravel() * gain
        data[j] = buf

    t = np.arange(n, dtype=np.float64) / sampling_rate

    return dict(channels=channels, data=data, sampling_rate=sampling_rate, t=t)