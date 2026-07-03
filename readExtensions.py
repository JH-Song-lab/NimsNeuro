# -*- coding: utf-8 -*-
"""
Created on Fri Jun 19 17:33:00 2026

@author: WoojaeButterworth
"""

from brpylib import NsxFile
import importrhsutilities

class readExtensions():
    
    def __init__(self):
        pass
    
def readNsx(path="", elec_ids="all", start_time_s=0):
    fileOpened = open(path,"rb")
    nsx_file = NsxFile(fileOpened)
    cont_data = nsx_file.getdata(elec_ids, start_time_s)
    nsx_file.close()
    fileOpened.close()
    
    return cont_data

def readRhs(path=""):
    cont_data, isLoaded = importrhsutilities.load_file(path)
    if isLoaded:
        return cont_data