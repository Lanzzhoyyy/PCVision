import json
from hardware_specs import supplement
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
ZIP = BASE / 'pc-part-dataset-main.zip'
OUTPUT = BASE / 'data/hardware/catalog.json'
FILES = {'cpu':'cpu', 'motherboard':'motherboard', 'ram':'memory', 'gpu':'video-card'}


def normalize(category, row):
    name = row.get('name')
    if not name:
        return None, {}
    if category == 'cpu':
        spec = {'tdp_w': row.get('tdp'), 'architecture': row.get('microarchitecture')}
    elif category == 'motherboard':
        spec = {'socket': row.get('socket'), 'form_factor': row.get('form_factor'), 'ram_slots': row.get('memory_slots'), 'max_ram_gb': row.get('max_memory')}
    elif category == 'ram':
        speed, modules = row.get('speed'), row.get('modules')
        if not isinstance(speed, list) or len(speed)!=2 or not isinstance(modules,list) or len(modules)!=2 or not all(isinstance(v,int) and v>0 for v in speed+modules):
            return None, {}
        generation, mhz = speed
        count, capacity = modules
        name = f'{name} ({count}x{capacity}GB) DDR{generation}-{mhz}'
        spec = {'type': f'DDR{generation}', 'mhz':mhz, 'modules':count, 'capacity_gb':count*capacity}
    else:
        spec = {'chipset':row.get('chipset'), 'vram_gb':row.get('memory'), 'length_mm':row.get('length')}
        name = f"{name} [{row.get('chipset') or 'unknown chipset'}, {row.get('memory') or '?'}GB]"
    return name, {k:v for k,v in spec.items() if v is not None and v != ''}


def main():
    catalog = {}
    with zipfile.ZipFile(ZIP) as archive:
        for category, filename in FILES.items():
            path = next(n for n in archive.namelist() if n.endswith(f'/data/json/{filename}.json'))
            parts = {}
            for row in json.loads(archive.read(path)):
                name, spec = normalize(category, row)
                if not name:
                    continue
                if name in parts:
                    # Keep only facts on which duplicate records agree.
                    parts[name] = {k:v for k,v in parts[name].items() if k in spec and spec[k]==v}
                else:
                    parts[name] = spec
            catalog[category] = {name: supplement(category, name, spec) for name, spec in parts.items()}
            print(f'{category}: {len(parts)} distinct labels')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Saved {OUTPUT}')


if __name__ == '__main__':
    main()
