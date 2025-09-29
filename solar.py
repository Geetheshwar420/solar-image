import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
import sunpy.map
import numpy as np

# --- App Title and Description ---
st.set_page_config(layout="wide")
st.title("☀️ Solar Image Coordinate Transformer")
st.write("""
This tool transforms a solar FITS image into a Heliographic (Latitude/Longitude) coordinate system,
matching the style of Figure 1 in Raju et al. (2023).
""")

# --- Sidebar for User Inputs ---
with st.sidebar:
    st.header("1. Upload FITS File")
    uploaded_file = st.file_uploader("Choose a .fits file (e.g., windows.fits)", type=["fits", "fit"])
    
    st.header("2. Define Box Centers")
    st.caption("Each box will be 7°x7° in longitude and latitude.")
    
    input_method = st.radio("Choose coordinate input method:", ("Manual Input", "File Upload"))
    
    box_centers_input = []
    coord_file = None

    if input_method == "Manual Input":
        st.subheader("Manual Coordinate Entry")
        for i in range(12):
            row = i // 3; col_num = i % 3
            if col_num == 0: cols = st.columns(3)
            with cols[col_num]:
                lon = st.number_input(f"Lon {i+1} (°)", -90.0, 90.0, 0.0, key=f"lon_{i}")
                lat = st.number_input(f"Lat {i+1} (°)", -90.0, 90.0, 0.0, key=f"lat_{i}")
                if lon != 0.0 or lat != 0.0: box_centers_input.append((lon, lat))
    else: # File Upload
        st.subheader("Upload Coordinates File")
        coord_file = st.file_uploader("Upload CSV or TXT file", type=['csv', 'txt'])
        st.info("File must contain 'longitude' and 'latitude' columns.")

    process_button = st.button("Generate Plots", type="primary")

# --- Main Panel for Displaying Plots ---
st.header("3. Results")

if process_button and uploaded_file is not None:
    try:
        uploaded_file.seek(0)
        with fits.open(uploaded_file) as hdul:
            original_header = hdul[0].header
            original_data = hdul[0].data
            if original_data is None: st.error("Validation Error: The uploaded FITS file has no image data."); st.stop()

        st.info("Non-standard FITS file detected. Building coordinate system manually...")
        
        new_header = {}
        new_header['CDELT1'] = original_header['PLATEX']; new_header['CDELT2'] = original_header['PLATEY']
        new_header['CUNIT1'] = 'arcsec'; new_header['CUNIT2'] = 'arcsec'
        new_header['CRPIX1'] = original_header['CRPIX1']; new_header['CRPIX2'] = original_header['CRPIX2']
        new_header['CTYPE1'] = 'HPLN-TAN'; new_header['CTYPE2'] = 'HPLT-TAN'
        date_obs_str = original_header['DATE-OBS'].split('(')[0].strip()
        new_header['DATE-OBS'] = date_obs_str
        new_header['WAVELNTH'] = original_header['LAMBDA']; new_header['WAVEUNIT'] = 'angstrom'
        new_header['RSUN_REF'] = 6.957e8; new_header['DSUN_OBS'] = 1.496e11
        
        solar_map = sunpy.map.Map(np.nan_to_num(original_data), new_header)

        # --- FIX IS HERE: Manually create the target FITS header ---
        shape_out = (1024, 1024)
        header_out = {
            'CDELT1': 180 / shape_out[1], 'CDELT2': 180 / shape_out[0],
            'CUNIT1': 'deg', 'CUNIT2': 'deg',
            'CRPIX1': shape_out[1] / 2 + 0.5, 'CRPIX2': shape_out[0] / 2 + 0.5,
            'CRVAL1': 0, 'CRVAL2': 0,
            'CTYPE1': 'HGLN-TAN', 'CTYPE2': 'HGLT-TAN',
            'NAXIS1': shape_out[1], 'NAXIS2': shape_out[0],
            'HGLT_OBS': solar_map.observer_coordinate.lat.deg,
            'DSUN_OBS': solar_map.observer_coordinate.radius.to(u.m).value,
            'DATE-OBS': solar_map.date.isot,
            'RSUN_REF': new_header['RSUN_REF']
        }

        reprojected_map = solar_map.reproject_to(header_out)
        
        if input_method == "File Upload":
            if coord_file is not None:
                df = pd.read_csv(coord_file)
                if 'longitude' in df.columns and 'latitude' in df.columns:
                    box_centers_input = list(zip(df['longitude'], df['latitude']))
                else: st.error("Error: Coordinate file needs 'longitude' and 'latitude' columns."); st.stop()
            else: st.warning("Please upload a coordinate file or switch to Manual Input."); st.stop()

        if not box_centers_input: st.warning("No coordinates were entered. Please enter coordinates."); st.stop()

        box_centers = [
            SkyCoord(lon=lon*u.deg, lat=lat*u.deg, frame=reprojected_map.coordinate_frame) 
            for lon, lat in box_centers_input
        ]
        box_size = 7 * u.deg

        fig = plt.figure(figsize=(12, 6))
        
        ax1 = fig.add_subplot(1, 2, 1)
        ax1.imshow(solar_map.data, cmap=solar_map.cmap, origin='lower')
        ax1.set_title("Original Image (Pixel Coordinates)"); ax1.set_xlabel("Pixels"); ax1.set_ylabel("Pixels")
        
        ax2 = fig.add_subplot(1, 2, 2, projection=reprojected_map)
        reprojected_map.plot(axes=ax2, title="Heliographic Coordinates (Lat/Lon)")
        ax2.coords.grid(color='black', alpha=0.5, linestyle=':')
        
        for center in box_centers:
            bottom_left = SkyCoord(lon=center.lon - box_size/2, lat=center.lat - box_size/2, frame=reprojected_map.coordinate_frame)
            reprojected_map.draw_quadrangle(bottom_left, axes=ax2, width=box_size, height=box_size, edgecolor='red', linewidth=1.5)
        
        st.pyplot(fig)

    except Exception as e:
        st.error(f"An error occurred during processing: {e}")
        st.exception(e)

elif process_button and uploaded_file is None:
    st.warning("Please upload a FITS file first.")