import json, os, glob, zipfile, tempfile, datetime as dt
import ee, streamlit as st, geopandas as gpd, pandas as pd
from shapely.geometry import mapping

ASSET = 'projects/ee-parth509sac/assets/155_reservoir'
BUFFER_M, BATCH, MAX_RETRY = 500, 3, 3
BAND_THR = {'VH': -24.5, 'VV': -17.0}

st.set_page_config(page_title='HydroSAR', layout='wide')

# ---------- EE init ----------
@st.cache_resource
def init_ee():
    info = dict(st.secrets['gee'])
    creds = ee.ServiceAccountCredentials(info['client_email'], key_data=json.dumps(info))
    ee.Initialize(creds, project=info['project_id'])
    return True
init_ee()

@st.cache_data(show_spinner='Loading reservoirs...')
def load_default():
    fc = ee.FeatureCollection(ASSET).sort('Index').select(
        ['Index', 'Reservoir', 'latitude', 'longitude', 'area_km'], None, False)
    return [f['properties'] for f in fc.getInfo()['features']]

def default_geom(idx):
    return ee.Feature(ee.FeatureCollection(ASSET)
                      .filter(ee.Filter.eq('Index', idx)).first()).geometry()

# ---------- SHP upload ----------
def read_zip(up):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'a.zip')
        with open(p, 'wb') as f: f.write(up.getvalue())
        zipfile.ZipFile(p).extractall(d)
        shps = glob.glob(os.path.join(d, '**', '*.shp'), recursive=True)
        if not shps: raise ValueError('No .shp found inside the zip.')
        gdf = gpd.read_file(shps[0])
    if gdf.crs is None: raise ValueError('Missing .prj (no CRS). Include the .prj file.')
    gdf = gdf[gdf.geometry.notna()]
    g4326 = gdf.to_crs(4326)
    geom = g4326.geometry.buffer(0).unary_union
    area = gdf.to_crs(6933).geometry.buffer(0).unary_union.area / 1e6
    return mapping(geom.simplify(0.00005)), geom.centroid.y, geom.centroid.x, area

# ---------- Core logic (same as original) ----------
def get_s1(geom, a, b, pas, band):
    c = (ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(geom).filterDate(a, b)
         .filter(ee.Filter.listContains('transmitterReceiverPolarisation', band))
         .filter(ee.Filter.eq('instrumentMode', 'IW')))
    if pas != 'Both':
        c = c.filter(ee.Filter.eq('orbitProperties_pass', pas.upper()))
    return c

def win_feat(geom, w, p):
    col = get_s1(geom, w[0], w[1], p['pass'], p['band'])
    n = col.size()
    img = col.median().select(p['band'])
    if p['radius'] > 0:
        img = img.focal_median(radius=p['radius'], units='meters')
    bg = geom.buffer(BUFFER_M)
    area = (img.lt(p['thr']).rename('W').multiply(ee.Image.pixelArea()).clip(bg)
            .reduceRegion(reducer=ee.Reducer.sum(), geometry=bg, scale=10,
                          maxPixels=1e13).get('W'))
    return ee.Feature(None, {'Date': w[0], 'Image_Count': n,
        'SAR_Water_Area_km2': ee.Algorithms.If(n.gt(0), ee.Number(area).multiply(1e-6), -1)})

def make_windows(s, e, days):
    out, t = [], s
    while t < e:
        n = min(t + dt.timedelta(days=days), e)
        out.append((t.isoformat(), n.isoformat())); t = t + dt.timedelta(days=days)
    return out

def run_reservoir(r, p, bar, txt):
    geom = r['geom']; wins = make_windows(p['start'], p['end'], p['win']); rows = []
    for i in range(0, len(wins), BATCH):
        batch = wins[i:i + BATCH]
        fc = ee.FeatureCollection([win_feat(geom, w, p) for w in batch])
        for k in range(MAX_RETRY + 1):
            try:
                res = fc.getInfo(); break
            except Exception as ex:
                if k == MAX_RETRY: st.warning(f"{r['name']}: batch skipped ({ex})"); res = None
        if res:
            for f in res['features']:
                pr = f['properties']
                if pr['Image_Count'] > 0:
                    rows.append({'Date': pr['Date'], 'Reservoir_Name': r['name'],
                                 'Latitude': r['lat'], 'Longitude': r['lon'],
                                 'Area_km2': r['area'], 'Image_Count': pr['Image_Count'],
                                 'SAR_Water_Area_km2': pr['SAR_Water_Area_km2']})
        bar.progress(min(1.0, (i + BATCH) / len(wins)))
        txt.text(f"{r['name']}: window {min(i + BATCH, len(wins))}/{len(wins)}")
    return pd.DataFrame(rows)

# ---------- UI ----------
st.title('💧 HydroSAR: Reservoir Water Area (Sentinel-1)')
ss = st.session_state
ss.setdefault('custom', []); ss.setdefault('res', {}); ss.setdefault('thr', -24.5)
defaults = load_default()
labels = {f"{d['Index']} - {d['Reservoir']}": d for d in defaults}

with st.sidebar:
    st.header('1. Reservoirs')
    sel = st.multiselect('Built-in (155)', list(labels))
    st.subheader('➕ Add your own SHP')
    up = st.file_uploader('Zipped shapefile (.shp .shx .dbf .prj)', type='zip')
    nm = st.text_input('Reservoir name')
    if st.button('Add reservoir'):
        if not up or not nm.strip(): st.error('Upload a zip and enter a name.')
        else:
            try:
                g, la, lo, ar = read_zip(up)
                ss.custom.append({'name': nm.strip(), 'geojson': g, 'lat': la, 'lon': lo, 'area': ar})
                st.success(f'Added {nm} ({ar:.2f} km²)')
            except Exception as ex: st.error(str(ex))
    for c in ss.custom: st.caption(f"✅ {c['name']} ({c['area']:.2f} km²)")
    if ss.custom and st.button('Clear added'): ss.custom = []; st.rerun()

    st.header('2. Settings')
    start = st.date_input('Start', dt.date(2023, 8, 1))
    end = st.date_input('End', dt.date(2026, 9, 29))
    band = st.selectbox('Band', ['VH', 'VV'],
        on_change=lambda: ss.update(thr=BAND_THR[ss.band_sel]), key='band_sel')
    win = st.number_input('Window (days)', 1, 60, 12)
    thr = st.number_input('Threshold (dB)', key='thr', step=0.5)
    rad = st.number_input('Focal median (m)', 0, 200, 30)
    pas = st.selectbox('Orbit pass', ['Both', 'Ascending', 'Descending'])
    run = st.button('▶ RUN ANALYSIS', type='primary')

if run:
    items = [{'name': d['Reservoir'], 'lat': d['latitude'], 'lon': d['longitude'],
              'area': d['area_km'], 'geom': default_geom(d['Index'])}
             for d in (labels[l] for l in sel)]
    items += [{**c, 'geom': ee.Geometry(c['geojson'])} for c in ss.custom]
    if not items: st.error('Select or add at least one reservoir.')
    elif start >= end: st.error('Start must be before end.')
    else:
        p = {'start': start, 'end': end, 'win': int(win), 'thr': float(thr),
             'radius': float(rad), 'pass': pas, 'band': ss.band_sel}
        ss.res = {}; ss.p = p
        ob = st.progress(0.0); bar = st.progress(0.0); txt = st.empty()
        for k, r in enumerate(items):
            ss.res[r['name']] = run_reservoir(r, p, bar, txt)
            ob.progress((k + 1) / len(items))
        txt.success('Done')

if ss.res:
    names = list(ss.res)
    view = st.selectbox('View', (['ALL (compare)'] if len(names) > 1 else []) + names)
    if view == 'ALL (compare)':
        df = pd.concat(ss.res.values())
        if df.empty: st.warning('No data.')
        else:
            piv = df.pivot_table(index='Date', columns='Reservoir_Name',
                                 values='SAR_Water_Area_km2')
            st.line_chart(piv)
    else:
        df = ss.res[view]
        if df.empty: st.warning('No Sentinel-1 images found in this range.')
        else:
            v = df['SAR_Water_Area_km2']
            c = st.columns(5)
            c[0].metric('Windows', len(df)); c[1].metric('Min km²', f'{v.min():.2f}')
            c[2].metric('Max km²', f'{v.max():.2f}'); c[3].metric('Mean km²', f'{v.mean():.2f}')
            c[4].metric('Images', int(df['Image_Count'].sum()))
            st.line_chart(df.set_index('Date')['SAR_Water_Area_km2'])
            st.download_button('⇩ Download CSV', df.to_csv(index=False),
                               f'{view}.csv', 'text/csv')
