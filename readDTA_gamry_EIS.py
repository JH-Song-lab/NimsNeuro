# -*- coding: utf-8 -*-
"""
Created on Thu Jul  9 17:12:14 2026

@author: WoojaeButterworth
"""

import os
from openpyxl import Workbook

folderpath = "C:/Users/WoojaeButterworth/Desktop/SIROF/SIROF/10sccm/Impedance/600s"

filelists = os.listdir(folderpath)
checker = False
linecount = 0
data_list = []
print(filelists)

write_wb = Workbook()

for filename in filelists:
    if filename.split('.')[-1] == "DTA":
        sheet = write_wb.create_sheet()
        sheet['A1'] = filename
        sheet['A2'] = 'Frequency (kHz)'
        sheet['B2'] = 'Impedance magnitude (Ohm)'
        sheet['C2'] = 'Phase (rad)'
        
        filename = folderpath+"/"+filename
        
        with open(filename,'rb') as file:
            while True:
                data = file.readline()
                
                if not data: 
                    checker = False
                    linecount = 0
                    break 
                
                if checker:
                    data_split = data.split(b'\t')
                    #print(data_split)
                    #print(len(data_split))
                    sheet[f'A{3+linecount}'] = float(data_split[3])/1000
                    sheet[f'B{3+linecount}'] = data_split[7]
                    sheet[f'C{3+linecount}'] = data_split[8]
                    linecount = linecount + 1
                    
                if data == b'\t#\ts\tHz\tohm\tohm\tV\tohm\t\xb0\tA\tV\t#\r\n':
                    checker = True
                    continue
                
                              
                ##print(data)
    continue

write_wb.save(folderpath+'/Impedance gathered.xlsx')
write_wb.close()