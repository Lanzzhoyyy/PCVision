"""Conservative supplementary platform facts; not a complete vendor-verified database.
Only apply mappings to explicitly recognized desktop families. Unknowns stay unknown.
"""
import re

BOARD_MEMORY = {'AM1':'DDR3','AM4':'DDR4','AM5':'DDR5','FM1':'DDR3','FM2':'DDR3','FM2+':'DDR3','LGA1155':'DDR3','LGA1200':'DDR4','LGA1851':'DDR5','sTR4':'DDR4','sTRX4':'DDR4'}
GPU_GENERATIONS = {'GeForce GTX 1650':3.0,'GeForce RTX 3060 12GB':4.0,'GeForce RTX 3060 8GB':4.0,'GeForce RTX 4060':4.0,'GeForce RTX 4070':4.0,'GeForce RTX 4090':4.0,'Radeon RX 6600':4.0,'Radeon RX 7800 XT':4.0}
EXACT = {'cpu': {'AMD 5350': {'socket':'AM1','ram_types':['DDR3'],'ram_mhz':{'DDR3':1600}}}, 'motherboard': {'ASRock A520M-HVS': {'ram_types':['DDR4'],'ram_form':'DIMM','pcie_gen':3.0,'chipset':'A520'}}}

def supplement(category, name, spec):
    extra = dict(EXACT.get(category, {}).get(name, {}))
    if category == 'cpu':
        match = re.fullmatch(r'AMD Ryzen [3579] (\d{4})(?:X3D|XT|X|G|GE|F)?', name)
        if match:
            model = match.group(1)
            arch = spec.get('architecture')
            if model[0] in '12345' and arch in ('Zen','Zen+','Zen 2','Zen 3'):
                extra.update(socket='AM4',ram_types=['DDR4'])
            elif model[0] in '789' and arch in ('Zen 4','Zen 5'):
                extra.update(socket='AM5',ram_types=['DDR5'])
        match = re.fullmatch(r'Intel Core i[3579]-(\d{5})(?:K|KF|F|T|KS)?',name)
        if match:
            gen = match.group(1)[:2]
            if gen in ('10','11') and spec.get('architecture') in ('Comet Lake','Rocket Lake'):
                extra.update(socket='LGA1200',ram_types=['DDR4'])
            elif gen in ('12','13','14') and spec.get('architecture') in ('Alder Lake','Raptor Lake','Raptor Lake Refresh'):
                extra.update(socket='LGA1700',ram_types=['DDR4','DDR5'])
    elif category == 'motherboard':
        socket = spec.get('socket')
        if socket in BOARD_MEMORY:
            extra.setdefault('ram_types',[BOARD_MEMORY[socket]])
        if socket == 'LGA1700' and re.search(r'\b(?:D4|DDR4)\b',name,re.I):
            extra.setdefault('ram_types',['DDR4'])
        elif socket == 'LGA1700' and re.search(r'\bDDR5\b',name,re.I):
            extra.setdefault('ram_types',['DDR5'])
    elif category == 'gpu' and spec.get('chipset') in GPU_GENERATIONS:
        extra['pcie_gen'] = GPU_GENERATIONS[spec['chipset']]
    elif category == 'ram' and re.search(r'\bSO[ -]?DIMM\b',name,re.I):
        extra['form']='SODIMM'
    return {**extra, **spec}
