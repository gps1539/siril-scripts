"""
**Processing script using sirilpy**

This script executes siril commands for background extraction, denoise and/or sharpening. It accepts arguments to define working directory, strengths, amounts etc. It can run headlessly i.e. without the siril UI open, so it can run on a server or cloud instance.

With the CosmicClarity and GraXpert the executables must be installed and configured using their sirilpy scripts 1st.

The script can be started directly from the siril GUI, siril command line and can also be started from a ssf script using the 'pyscript' command i.e. pyscript GPS_Process.py. Such a ssf script can run the script several times i.e. to try different settings. The commands will process all fit(s) files found in the supplied working directory.

Example ssf script to run this script
---
requires 1.3.6
pyscript GPS_Process.py -d <workspace> -dc 0.5
pyscript GPS_Process.py -d <workspace> -sc 0.5 0.5 5
---

Processing for Siril
from Graham Smith (2025, 2026)

SPDX-License-Identifier: GPL-3.0-or-later
-----
0.1.4	Initial submittal for merge request
0.1.5   Adds AutoBGE, Autostretch, Statistical Stretch and Multiple process file handling
0.1.6   Adds SetiAstroPro CC denoise and sharpen. Script now sharpens before denoise. 
0.1.7   Handle working directory with spaces. Show siril config path when config file is missing.
0.1.8   Set Cuda 'expandable_segments:True' for better GPU memory allocation
0.1.9	SPCC improvements
0.2.0	Adds cropping and better handling of siril and setiastro python version mismatch
0.2.1   Add option to separate starmask and starless processing, with starmask combine factor 
0.2.2   Add option to run synthstar on starmask and GUI improvements
0.2.3   Add stride input for starnet
0.2.4   Adds GUI to select SPCC sensors and filters
0.2.5	Run starnet after SPCC and bge
0.2.6 	Add aberration correction to SetiAstroPro CC sharpen
0.2.7	Add GUI to create executable config file
0.2.8   Removes CosmicClarity denoise and sharpen, adds AutoGradientRemoval
0.2.9   Add SyQon starless, sharpen and denoise. Removes synthstar
0.3.0 	Add support for SAS CC AI4/AI5, plus code clean up
0.3.1	Add SAS CC Darkstar
"""

import sys
import os
import subprocess
import shutil
import sirilpy as s
import argparse
import re

VERSION = "0.3.1"

# PyQt6 for GUI
try:
	from PyQt6.QtWidgets import (
		QApplication, QComboBox, QDialog, QLabel, QLineEdit, QPushButton, QCheckBox, QToolTip, QScrollArea,
		QVBoxLayout, QHBoxLayout, QFormLayout, QDialogButtonBox, QMessageBox, QFrame, QGroupBox, QWidget, QFileDialog
	)
except ImportError:
	# Silently fail if PyQt6 is not installed, as it's optional for CLI mode.
	pass

FITS_EXTENSIONS = ('.fits', '.fit', '.fts', '.fz')

original_images = []
processed_images = []

def get_pending_images(workdir):
	os.chdir(workdir)
	return [
		image for image in os.listdir()
		if image.endswith(FITS_EXTENSIONS) and image not in processed_images
	]

def get_newest_fits_image(workdir):
	os.chdir(workdir)
	newest = max(
		(
			entry for entry in os.scandir(workdir)
			if entry.is_file() and entry.name.endswith(FITS_EXTENSIONS)
		),
		key=lambda entry: entry.stat().st_mtime,
		default=None,
	)
	if newest is None:
		raise FileNotFoundError(f"No FITS image found in {workdir}")
	return newest.name

def create_execute_config(config_file_path):
	utility = os.path.basename(config_file_path).split('_')[1].split('.')[0]
	start_dir = ""  # e.g., "/home/user" or "" for default
	file_filter = "All Files (*)"
	file_path, _ = QFileDialog.getOpenFileName(parent=None, caption=f"Select the executable for {utility}", directory=start_dir, filter=file_filter)
	
	if file_path:
		print("Selected file:", file_path)
		with open(config_file_path, 'w') as file:
			file.write(file_path)
		return file_path
	print("No file selected")
	return None

def _get_saspro_paths():
	config_dir = siril.get_siril_configdir()
	config_file_path = os.path.join(config_dir, "sirilcc_saspro.conf")
	if os.path.isfile(config_file_path):
		with open(config_file_path, 'r') as file:
			executable_path = file.readline().strip()
	elif len(sys.argv) == 1 and 'QFileDialog' in globals():
		executable_path = create_execute_config(config_file_path)
		if not executable_path:
			raise RuntimeError("SetiAstro Suite Pro executable selection was cancelled.")
	else:
		raise FileNotFoundError(
			f"Executable not configured. Please create file 'sirilcc_saspro.conf' in your siril config directory {config_dir} with a line containing the path to setiastrosuitepro."
		)
	python_path = executable_path.replace("setiastrosuitepro", "python")
	return python_path, executable_path

def _run_saspro_cc(workdir, progress_label, build_cc_args):
	os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
	python_path, executable_path = _get_saspro_paths()
	percent_re = re.compile(r"(\d+\.?\d*)%")
	my_env = os.environ.copy()
	my_env.pop("PYTHONPATH", None)

	for image in get_pending_images(workdir):
		siril.log(image)
		cmd = [python_path, executable_path, *build_cc_args(image)]
		print(" ".join(cmd))

		process = subprocess.Popen(
			cmd, shell=False, env=my_env,
			stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
			text=True, encoding='utf-8'
		)
		if process.stdout:
			for line in iter(process.stdout.readline, ''):
				line = line.strip()
				if not line:
					continue
				m = percent_re.search(line)
				if m:
					try:
						pct = float(m.group(1))
						siril.update_progress(progress_label, pct / 100.0)
					except ValueError:
						siril.log(line)
				else:
					siril.log(line)
		returncode = process.wait()
		if returncode != 0:
			raise RuntimeError(f"SetiAstro CC {progress_label} failed on {image} with exit code {returncode}")
		processed_images.append(image)

def abe(workdir, npoints, polydegree, rbfsmooth):
	for image in get_pending_images(workdir):
		siril.log("Starting background extraction on " + image)
		siril.cmd("load", image)
		siril.cmd(f"pyscript AutoBGE.py -npoints {npoints} -polydegree {polydegree} -rbfsmooth {rbfsmooth}")
		newimage = f"{os.path.splitext(image)[0]}_ab{npoints}-{polydegree}-{rbfsmooth}"
		siril.cmd("save", newimage)
		processed_images.append(image)

def agr(workdir, scale, smoothness, protect_threshold, protect_amount, downsample):
	for image in get_pending_images(workdir):
		siril.log("Starting gradient extraction on " + image)
		siril.cmd("load", image)
		siril.cmd(f"pyscript AutoGradientRemoval.py -scale {scale} -smoothness {smoothness} -protect_threshold {protect_threshold} -protect_amount {protect_amount} -downsample {downsample} -mode subtract")
		newimage = f"{os.path.splitext(image)[0]}_ag{scale}-{smoothness}-{protect_threshold}-{protect_amount}-{downsample}"
		siril.cmd("save", newimage)
		processed_images.append(image)

def autostretch(workdir):
	for image in get_pending_images(workdir):
		siril.log("Auto stretching " + image)
		siril.cmd("load", image)
		siril.cmd("autostretch -linked")
		newimage = f"{os.path.splitext(image)[0]}_as"
		siril.cmd("save", newimage)
		processed_images.append(image)

def bkg(workdir, smooth):
	for image in get_pending_images(workdir):
		siril.log("Starting background extraction on " + image)
		siril.cmd("load", image)
		siril.cmd("subsky -rbf -samples=20 -tolerance=1.0 -smooth=" + smooth)
		newimage = f"{os.path.splitext(image)[0]}_b{smooth}"
		siril.cmd("save", newimage)
		processed_images.append(image)
			
def bkg_GraX(workdir, bkg_grax):
	for image in get_pending_images(workdir):
		siril.log("Starting GraXpert background extraction on " + image)
		siril.cmd("load", image)
		siril.cmd("pyscript GraXpert-AI.py -bge -smoothing " + bkg_grax)
		newimage = f"{os.path.splitext(image)[0]}_bg{bkg_grax}"
		siril.cmd("save", newimage)
		processed_images.append(image)

def crop(workdir, crop_values):
	for image in get_pending_images(workdir):
		for c in crop_values:
			siril.log(f"Cropping {image} by {c}%")
			siril.cmd("load", image)
			header = siril.get_image_fits_header(return_as='dict')
			naxis1 = float(header['NAXIS1'])
			naxis2 = float(header['NAXIS2'])
			x_crop = naxis1 * (float(c) / 100.0)
			y_crop = naxis2 * (float(c) / 100.0)
			x = naxis1 - (x_crop * 2.0)
			y = naxis2 - (y_crop * 2.0)
			siril.cmd(f"crop {x_crop} {y_crop} {x} {y}")
			newimage = f"{os.path.splitext(image)[0]}_c{c}"
			siril.cmd("save", newimage)
		processed_images.append(image)

def darkstar(workdir, ai_model):
	def build_args(image):
		from astropy.io import fits
		with fits.open(image) as hdu:
		    value = hdu[0].header.get("ROWORDER")
		if value == 'TOP-DOWN':
			order = 'top-down'
		else: 
			order = 'bottom-up'
		newimage = f"{os.path.splitext(image)[0]}_less.fit"
		return [
			"cc", "darkstar", "--gpu", "--star-removal-mode", "unscreen", 
			"--show-extracted-stars", "--row-order", order, 
			"--ai-version", ai_model, "-i", image, "-o", newimage
		]
	_run_saspro_cc(workdir, "Darkstar", build_args)		

def denoise(workdir):
	for image in get_pending_images(workdir):
		siril.log("Starting denoise on " + image)
		siril.cmd("load", image)
		siril.cmd("denoise -indep -vst")
		newimage = f"{os.path.splitext(image)[0]}_d"
		siril.cmd("save", newimage)
		processed_images.append(image)

def denoise_GraX(workdir, denoise_grax):
	for image in get_pending_images(workdir):
		siril.log("Starting GraXpert denoise on " + image)
		siril.cmd("load", image)
		siril.cmd("pyscript GraXpert-AI.py -gpu -denoise -strength " + denoise_grax)
		newimage = f"{os.path.splitext(image)[0]}_dg{denoise_grax}"
		siril.cmd("save", newimage)
		processed_images.append(image)

def denoise_SyQon(workdir, strength):
	for image in get_pending_images(workdir):
		siril.log("Starting Prism denoise on " + image)
		siril.cmd("load", image)
		siril.cmd(f"pyscript Prism.py --modulation {strength} --tile-size 512 --overlap 64 --pad 96 --stretch-method statistical --stretch-target 0.25")
		newimage = f"{os.path.splitext(image)[0]}_dsy-{strength}"
		siril.cmd("save", newimage)
		processed_images.append(image)

def denoise_SA(workdir, ai_model, mode, luma_amount, color_amount):
	def build_args(image):
		newimage = f"{os.path.splitext(image)[0]}_dsa-{mode}-{luma_amount}-{color_amount}.fit"
		return [
			"cc", "denoise", "--gpu", "--chunk-size", "128", "--overlap", "40",
			"--denoise-mode", mode, "--denoise-luma", luma_amount,
			"--denoise-color", color_amount, "--separate-channels",
			"--ai-version", ai_model, "-i", image, "-o", newimage
		]
	_run_saspro_cc(workdir, "Denoise", build_args)

def get_sensors_filters():
	list_names = ("oscsensor", "monosensor", "oscfilter", "redfilter", "bluefilter", "greenfilter")
	results = []
	siril.connect()
	try:
		for name in list_names:
			siril.cmd("clear")
			siril.cmd("SPCC_list", name)
			log = siril.get_siril_log()
			items = [
				(line.split(":", 3)[3] if line.count(":") >= 3 else line.split(":", 1)[-1]).strip()
				for line in log.replace("\x00", "").splitlines()[2:]
				if line.strip()
			]
			results.append(items)
	finally:
		siril.disconnect()
	return tuple(results)
			
def multiprocess(workdir):
	os.chdir(workdir)
	base_directory = 'Processed_'
	index = 1
	while os.path.isdir(f"{base_directory}{index}"):
		index += 1
	target_dir = os.path.join(workdir, f"{base_directory}{index}")
	os.makedirs(target_dir)
	for image in os.listdir():
		if image.endswith(FITS_EXTENSIONS) and image not in original_images:
			shutil.move(image, target_dir)

def pixelmath(workdir, combine_factor):
	os.chdir(workdir)
	stars = None
	less = None
	for entry in os.listdir():
		if not entry.endswith(FITS_EXTENSIONS):
			continue
#		if "mask" in entry:
		elif "mask" in entry or "_star" in entry:
#		if entry.startswith(("starnetmask", "starmask")):
			stars = entry
#		elif entry.startswith("starless"):
		elif "less" in entry:
			less = entry
	if stars is None or less is None:
		raise FileNotFoundError(f"Could not find both starless and starmask FITS files in {workdir}")
	siril.cmd(f"PM '${less}$ + (${stars}$ * {combine_factor}) / (1 + ${less}$ * ${stars}$)'")
	newimage = f"{os.path.splitext(less.removeprefix('starless_'))[0]}_combined"
	siril.cmd("save", newimage)
	processed_images.extend([less, stars])

def sharpen(workdir):
	for image in get_pending_images(workdir):
		siril.log("Starting sharpen on " + image)
		siril.cmd("load", image)
		siril.cmd("rl -gdstep=0.0003 -iters=40 -alpha=3000 -tv")
		siril.cmd("rl -gdstep=0.0002 -iters=40 -alpha=3000 -tv")
		siril.cmd("rl -gdstep=0.0001 -iters=40 -alpha=3000 -tv")
		newimage = f"{os.path.splitext(image)[0]}_ss"
		siril.cmd("save", newimage)
		processed_images.append(image)

def sharpen_SA(workdir, ai_model, mode, stellar_amount, non_stellar_amount):
	def build_args(image):
		newimage = f"{os.path.splitext(image)[0]}_ssa-{mode.rsplit()[0]}-{non_stellar_amount}-{stellar_amount}.fit"
		return [
			"cc", "sharpen", "--gpu", "--chunk-size", "128", "--overlap", "40",
			"--stellar-correct-mode", "correct_sharpen", "--sharpening-mode", mode,
			"--nonstellar-amount", non_stellar_amount, "--stellar-amount", stellar_amount,
			"--auto-psf", "--ai-version", ai_model, "-i", image, "-o", newimage
		]
	_run_saspro_cc(workdir, "Sharpen", build_args)
			
def sharpen_GraX(workdir, mode, strength):
	for image in get_pending_images(workdir):
		siril.log("Starting GraXpert sharpen on " + image)
		siril.cmd("load", image)
		if mode in ("both", "object"):
			siril.cmd("pyscript GraXpert-AI.py -gpu -deconv_obj -strength " + strength)
		if mode in ("both", "stellar"):
			siril.cmd("pyscript GraXpert-AI.py -gpu -deconv_stellar -strength " + strength)
		newimage = f"{os.path.splitext(image)[0]}_sg{mode}{strength}"
		siril.cmd("save", newimage)
		processed_images.append(image)

def sharpenSyQon(workdir, star_level, nebula_level):
	for image in get_pending_images(workdir):
		siril.log("Starting Parallax sharpen on " + image)
		siril.cmd("load", image)
		siril.cmd(f"pyscript Parallax.py --star-level {star_level} --sharpen {nebula_level} --linked --overlap 64 --tile 512 --pad 96")
		newimage = f"{os.path.splitext(image)[0]}_ssy-{star_level}-{nebula_level}"
		siril.cmd("save", newimage)
		processed_images.append(image)

def spcc(workdir, spcc_type, sensor, oscfilter=None, rfilter=None, gfilter=None, bfilter=None):
	for image in get_pending_images(workdir):
		siril.log("Starting SPCC on " + image)
		siril.cmd("load", image)
		siril.cmd("platesolve")
		if spcc_type == 'OSC':
			print(f'spcc "-oscsensor={sensor}" "-oscfilter={oscfilter}"')
			siril.cmd(f'spcc "-oscsensor={sensor}" "-oscfilter={oscfilter}"')
		elif spcc_type == 'mono':
			siril.cmd(f'spcc "-monosensor={sensor}" "-rfilter={rfilter}" "-gfilter={gfilter}" "-bfilter={bfilter}"')
		newimage = f"{os.path.splitext(image)[0]}_spcc"
		siril.cmd("save", newimage)
		processed_images.append(image)

def starnet(workdir, upscale_factor, stride):
	image = get_newest_fits_image(workdir)
	siril.log("Running starnet on " + image)
	siril.cmd("load", image)
	if upscale_factor == 2:
		upscale = '--upsample'
	elif upscale_factor == 1:
		upscale = ''
	else:
		raise ValueError("Upscale factor needs to be 1 or 2")
	siril.cmd(f"pyscript StarNet.py {upscale} --stride {int(stride)} --linear")
	newimage = f"starless_{os.path.splitext(image)[0]}"
	siril.cmd("save", newimage)
	processed_images.append(image)

def starless(workdir, tilesize, overlap):
	image = get_newest_fits_image(workdir)
	siril.log("Running starless on " + image)
	siril.cmd("load", image)
	siril.cmd(f"pyscript Starless.py --tile-size {int(tilesize)} --overlap {int(overlap)}")
	processed_images.append(image)
			
def statstretch(workdir, hdr_amount, hdr_knee, boost_amount):
	for image in get_pending_images(workdir):
		siril.log("Stretching " + image)
		siril.cmd("load", image)
		siril.cmd(f"pyscript Statistical_Stretch.py -linked -normalize -hdr -hdramount {hdr_amount} -hdrknee {hdr_knee} -boost {boost_amount}")
		newimage = f"{os.path.splitext(image)[0]}_ss{hdr_amount}-{hdr_knee}-{boost_amount}"
		siril.cmd("save", newimage)
		processed_images.append(image)			

def run_gui():
	if 'QApplication' not in globals():
		print("PyQt6 is not installed. Please install it to use the GUI.")
		print("pip install PyQt6")
		return

	class ProcessingDialog(QDialog):
		def __init__(self, parent=None):
			super().__init__(parent)
			self.setWindowTitle("Siril GPS_Processing")
			self.setMinimumWidth(1020)
			self.setMinimumHeight(800)
			
			main_layout = QVBoxLayout(self)

			# --- Working Directory (Top) ---
			dir_group = QGroupBox()
			dir_form = QFormLayout(dir_group)
			self.workdir_input = QLineEdit(os.getcwd())
			self.workdir_input.setToolTip("All fit(s) files in working directory will be processed")
			dir_form.addRow("Working Directory:", self.workdir_input)
			main_layout.addWidget(dir_group)

			# --- Scroll Area for Parameters ---
			scroll = QScrollArea()
			scroll.setWidgetResizable(True)
			scroll_content = QWidget()
			scroll_layout = QVBoxLayout(scroll_content)
			scroll.setWidget(scroll_content)
			main_layout.addWidget(scroll)

			def create_aligned_label(text, width=85):
				lbl = QLabel(text)
				lbl.setFixedWidth(width)
				return lbl

			def add_aligned_row(form, checkbox, layout):
				checkbox.setFixedWidth(200)
				form.addRow(checkbox, layout)

			# --- 1. Basic Setup Group ---
			basic_group = QGroupBox("1. Crop, Star processing and/or Background Extraction")
			basic_form = QFormLayout(basic_group)

			self.crop_cb = QCheckBox("Crop image")
			self.crop_value = QLineEdit("1")
			self.crop_value.setFixedWidth(40)
			self.crop_value.setToolTip("Provide one or more crop percentage(s)")
			self.crop_value.setEnabled(False)
			self.crop_cb.toggled.connect(self.crop_value.setEnabled)
			crop_layout = QHBoxLayout()
			crop_layout.setSpacing(10)
			crop_layout.addWidget(create_aligned_label("%(s)"))
			crop_layout.addWidget(self.crop_value)
			crop_layout.addStretch()
			add_aligned_row(basic_form, self.crop_cb, crop_layout)

			self.darkstar_cb = QCheckBox("Darkstar")
			self.darkstar_aimodel = QComboBox()
			self.darkstar_aimodel.addItems(['AI4', 'AI5'])
			self.darkstar_aimodel.setFixedWidth(80)
			self.darkstar_aimodel.setEnabled(False)
			self.darkstar_combine_factor = QLineEdit("0.5")
			self.darkstar_combine_factor.setFixedWidth(40)
			self.darkstar_combine_factor.setEnabled(False)
			self.darkstar_cb.toggled.connect(self.darkstar_aimodel.setEnabled)
			self.darkstar_cb.toggled.connect(self.darkstar_combine_factor.setEnabled)
			darkstar_layout = QHBoxLayout()
			darkstar_layout.setSpacing(10)
			darkstar_layout.addWidget(create_aligned_label("AI Model"))
			darkstar_layout.addWidget(self.darkstar_aimodel)
			darkstar_layout.addWidget(create_aligned_label("Star Factor"))
			darkstar_layout.addWidget(self.darkstar_combine_factor)
			darkstar_layout.addStretch()
			add_aligned_row(basic_form, self.darkstar_cb, darkstar_layout)

			self.starless_cb = QCheckBox("Starless")
			self.tilesize = QLineEdit("512")
			self.tilesize.setFixedWidth(40)
			self.tilesize.setEnabled(False)
			self.overlap = QLineEdit("64")
			self.overlap.setFixedWidth(40)
			self.overlap.setEnabled(False)
			self.starless_combine_factor = QLineEdit("0.5")
			self.starless_combine_factor.setFixedWidth(40)
			self.starless_combine_factor.setEnabled(False)
			self.starless_cb.toggled.connect(self.tilesize.setEnabled)
			self.starless_cb.toggled.connect(self.overlap.setEnabled)
			self.starless_cb.toggled.connect(self.starless_combine_factor.setEnabled)
			starless_layout = QHBoxLayout()
			starless_layout.setSpacing(10)
			starless_layout.addWidget(create_aligned_label("Tile size"))
			starless_layout.addWidget(self.tilesize)
			starless_layout.addWidget(create_aligned_label("Overlap"))
			starless_layout.addWidget(self.overlap)
			starless_layout.addWidget(create_aligned_label("Star factor:"))
			starless_layout.addWidget(self.starless_combine_factor)
			starless_layout.addStretch()
			add_aligned_row(basic_form, self.starless_cb, starless_layout)
			
			self.starnet_cb = QCheckBox("Starnet")
			self.scale_factor = QLineEdit("1")
			self.scale_factor.setFixedWidth(40)
			self.scale_factor.setEnabled(False)
			self.stride = QLineEdit("256")
			self.stride.setFixedWidth(40)
			self.stride.setEnabled(False)
			self.starnet_combine_factor = QLineEdit("0.5")
			self.starnet_combine_factor.setFixedWidth(40)
			self.starnet_combine_factor.setEnabled(False)
			self.starnet_cb.toggled.connect(self.scale_factor.setEnabled)
			self.starnet_cb.toggled.connect(self.stride.setEnabled)
			self.starnet_cb.toggled.connect(self.starnet_combine_factor.setEnabled)
			starnet_layout = QHBoxLayout()
			starnet_layout.setSpacing(10)
			starnet_layout.addWidget(create_aligned_label("Scale"))
			starnet_layout.addWidget(self.scale_factor)
			starnet_layout.addWidget(create_aligned_label("Stride"))
			starnet_layout.addWidget(self.stride)
			starnet_layout.addWidget(create_aligned_label("Star factor:"))
			starnet_layout.addWidget(self.starnet_combine_factor)
			starnet_layout.addStretch()
			add_aligned_row(basic_form, self.starnet_cb, starnet_layout)

			self.abe_cb = QCheckBox("Auto Bkg Extract")
			self.abe_npoints = QLineEdit("100")
			self.abe_polydegree = QLineEdit("2")
			self.abe_rbfsmooth = QLineEdit("0.1")
			self.abe_npoints.setFixedWidth(40)
			self.abe_npoints.setEnabled(False)
			for w in [self.abe_polydegree, self.abe_rbfsmooth]:
				w.setFixedWidth(40)
				w.setEnabled(False)
			self.abe_cb.toggled.connect(self.abe_npoints.setEnabled)
			self.abe_cb.toggled.connect(self.abe_polydegree.setEnabled)
			self.abe_cb.toggled.connect(self.abe_rbfsmooth.setEnabled)
			abe_layout = QHBoxLayout()
			abe_layout.setSpacing(10)
			abe_layout.addWidget(create_aligned_label("Npoints"))
			abe_layout.addWidget(self.abe_npoints)
			abe_layout.addWidget(create_aligned_label("Polydegree"))
			abe_layout.addWidget(self.abe_polydegree)
			abe_layout.addWidget(create_aligned_label("Rbfsmooth"))
			abe_layout.addWidget(self.abe_rbfsmooth)
			abe_layout.addStretch()
			add_aligned_row(basic_form, self.abe_cb, abe_layout)

			self.agr_cb = QCheckBox("Auto Gradient Extract")
			self.agr_scale = QLineEdit("5.0")
			self.agr_smoothness = QLineEdit("1.0")
			self.agr_protect_threshold = QLineEdit("0.05")
			self.agr_protect_amount = QLineEdit("0.5")	
			self.agr_downsample = QLineEdit("4")					
			self.agr_scale.setFixedWidth(40)
			self.agr_scale.setEnabled(False)
			for w in [self.agr_smoothness, self.agr_protect_threshold, self.agr_protect_amount, self.agr_downsample]:
				w.setFixedWidth(40)
				w.setEnabled(False)
			self.agr_cb.toggled.connect(self.agr_scale.setEnabled)
			self.agr_cb.toggled.connect(self.agr_smoothness.setEnabled)
			self.agr_cb.toggled.connect(self.agr_protect_threshold.setEnabled)
			self.agr_cb.toggled.connect(self.agr_protect_amount.setEnabled)
			self.agr_cb.toggled.connect(self.agr_downsample.setEnabled)					
			agr_layout = QHBoxLayout()
			agr_layout.setSpacing(10)
			agr_layout.addWidget(create_aligned_label("Scale"))
			agr_layout.addWidget(self.agr_scale)
			agr_layout.addWidget(create_aligned_label("Smoothness"))
			agr_layout.addWidget(self.agr_smoothness)
			agr_layout.addWidget(create_aligned_label("Threshold"))
			agr_layout.addWidget(self.agr_protect_threshold)
			agr_layout.addWidget(create_aligned_label("Amount"))
			agr_layout.addWidget(self.agr_protect_amount)
			agr_layout.addWidget(create_aligned_label("Downsample"))
			agr_layout.addWidget(self.agr_downsample)			
			agr_layout.addStretch()
			add_aligned_row(basic_form, self.agr_cb, agr_layout)
		
			
			self.bkg_cb = QCheckBox("Siril Bkg Extraction")
			self.bkg_smooth = QLineEdit("0.5")
			self.bkg_smooth.setFixedWidth(40)
			self.bkg_smooth.setEnabled(False)
			self.bkg_cb.toggled.connect(self.bkg_smooth.setEnabled)

			self.bkg_grax_cb = QCheckBox("GraXpert Bkg Extraction")
			self.bkg_grax_cb.setFixedWidth(185)
			self.bkg_grax_smooth = QLineEdit("0.5")
			self.bkg_grax_smooth.setFixedWidth(40)
			self.bkg_grax_smooth.setEnabled(False)
			self.bkg_grax_cb.toggled.connect(self.bkg_grax_smooth.setEnabled)

			bkg_divider = QFrame()
			bkg_divider.setFixedWidth(2)
			bkg_divider.setStyleSheet("background-color: #777;")

			bkg_layout = QHBoxLayout()
			bkg_layout.setSpacing(0)
			bkg_layout.addWidget(create_aligned_label("Smoothing"))
			bkg_layout.addSpacing(10)
			bkg_layout.addWidget(self.bkg_smooth)
			bkg_layout.addSpacing(51)
			bkg_layout.addWidget(bkg_divider)
			bkg_layout.addSpacing(52)
			bkg_layout.addWidget(self.bkg_grax_cb)
			bkg_layout.addSpacing(10)
			bkg_layout.addWidget(create_aligned_label("Smoothing"))
			bkg_layout.addSpacing(10)
			bkg_layout.addWidget(self.bkg_grax_smooth)
			bkg_layout.addStretch()
			add_aligned_row(basic_form, self.bkg_cb, bkg_layout)

			self.spcc_cb = QCheckBox("SPCC")
			self.spcc_sensor = QComboBox()
			self.spcc_sensor.setFixedWidth(80)
			self.osc_cb = QCheckBox("OSC")
			self.osc_cb.setFixedWidth(95)
			self.spcc_filter1 = QComboBox()
			self.spcc_filter1.setFixedWidth(80)
			self.spcc_filter2 = QComboBox()
			self.spcc_filter2.setFixedWidth(80)
			self.spcc_filter3 = QComboBox()
			self.spcc_filter3.setFixedWidth(80)
			self.spcc_sensor.setEnabled(False)
			self.osc_cb.setEnabled(False)
			self.spcc_filter1.setEnabled(False)
			self.spcc_filter2.setEnabled(False)	
			self.spcc_filter3.setEnabled(False)
			self.spcc_cb.toggled.connect(self.on_spcc_toggled)
			self.osc_cb.toggled.connect(lambda: self.on_spcc_toggled(self.spcc_cb.isChecked()))
			spcc_layout = QHBoxLayout()
			spcc_layout.setSpacing(10)
			spcc_layout.addWidget(create_aligned_label("Sensor:"))
			spcc_layout.addWidget(self.spcc_sensor)
			spcc_layout.addWidget(self.osc_cb)
			spcc_layout.addWidget(create_aligned_label("Filter(s):"))
			spcc_layout.addWidget(self.spcc_filter1)
			spcc_layout.addWidget(self.spcc_filter2)	
			spcc_layout.addWidget(self.spcc_filter3)					
			spcc_layout.addStretch()
			add_aligned_row(basic_form, self.spcc_cb, spcc_layout)

			scroll_layout.addWidget(basic_group)

			# --- 2. Sharpening Group ---
			sharpen_group = QGroupBox("2. Sharpening")
			sharpen_form = QFormLayout(sharpen_group)

			self.sharpen_cb = QCheckBox("Siril Sharpen")
			sharpen_form.addRow(self.sharpen_cb)

			self.sharpen_ssa_cb = QCheckBox("Setiastro CC Sharpen")
			self.sharpen_ssa_aimodel = QComboBox()
			self.sharpen_ssa_aimodel.addItems(['AI4', 'AI5'])
			self.sharpen_ssa_mode = QComboBox()
			self.sharpen_ssa_mode.addItems(['Both', 'Stellar Only' ,'Non-Stellar Only'])
			self.sharpen_ssa_stellar_amount = QLineEdit("0.5")
			self.sharpen_ssa_non_stellar_amount = QLineEdit("0.5")
			self.sharpen_ssa_aimodel.setFixedWidth(80)
			self.sharpen_ssa_aimodel.setEnabled(False)
			self.sharpen_ssa_mode.setFixedWidth(130)
			self.sharpen_ssa_mode.setEnabled(False)
			for w in [self.sharpen_ssa_stellar_amount, self.sharpen_ssa_non_stellar_amount]:
				w.setFixedWidth(40)
				w.setEnabled(False)
			self.sharpen_ssa_cb.toggled.connect(self.update_sharpen_ssa_options)
			self.sharpen_ssa_aimodel.currentTextChanged.connect(self.update_sharpen_ssa_options)
			self.sharpen_ssa_mode.currentTextChanged.connect(self.update_sharpen_ssa_options)
			sharpen_ssa_layout = QHBoxLayout()
			sharpen_ssa_layout.setSpacing(10)
			sharpen_ssa_layout.addWidget(create_aligned_label("AI mode"))
			sharpen_ssa_layout.addWidget(self.sharpen_ssa_aimodel)
			sharpen_ssa_layout.addWidget(create_aligned_label("Stellar"))
			sharpen_ssa_layout.addWidget(self.sharpen_ssa_stellar_amount)
			sharpen_ssa_layout.addWidget(create_aligned_label("Non-Stellar"))
			sharpen_ssa_layout.addWidget(self.sharpen_ssa_non_stellar_amount)
			sharpen_ssa_layout.addWidget(create_aligned_label("Mode"))
			sharpen_ssa_layout.addWidget(self.sharpen_ssa_mode)
			sharpen_ssa_layout.addStretch()
			add_aligned_row(sharpen_form, self.sharpen_ssa_cb, sharpen_ssa_layout)

			self.sharpen_grax_cb = QCheckBox("GraXpert Sharpen")
			self.sharpen_grax_mode = QComboBox()
			self.sharpen_grax_mode.addItems(['both', 'object' ,'stellar'])
			self.sharpen_grax_strength = QLineEdit("0.5")
			self.sharpen_grax_mode.setFixedWidth(80)
			self.sharpen_grax_mode.setEnabled(False)
			for w in [self.sharpen_grax_strength]:
				w.setFixedWidth(40)
				w.setEnabled(False)
			self.sharpen_grax_cb.toggled.connect(self.sharpen_grax_mode.setEnabled)
			self.sharpen_grax_cb.toggled.connect(self.sharpen_grax_strength.setEnabled)
			sharpen_grax_layout = QHBoxLayout()
			sharpen_grax_layout.setSpacing(10)
			sharpen_grax_layout.addWidget(create_aligned_label("Mode"))
			sharpen_grax_layout.addWidget(self.sharpen_grax_mode)	
			sharpen_grax_layout.addWidget(create_aligned_label("Strength"))
			sharpen_grax_layout.addWidget(self.sharpen_grax_strength)
			sharpen_grax_layout.addStretch()
			add_aligned_row(sharpen_form, self.sharpen_grax_cb, sharpen_grax_layout)
			scroll_layout.addWidget(sharpen_group)

			self.sharpen_syqon_cb = QCheckBox("Parallax Sharpen")
			self.sharpen_syqon_star_strength = QLineEdit("2.0")
			self.sharpen_syqon_nebula_strength = QLineEdit("0.5")
			for w in [self.sharpen_syqon_star_strength, self.sharpen_syqon_nebula_strength]:
				w.setFixedWidth(40)
				w.setEnabled(False)
			self.sharpen_syqon_cb.toggled.connect(self.sharpen_syqon_star_strength.setEnabled)
			self.sharpen_syqon_cb.toggled.connect(self.sharpen_syqon_nebula_strength.setEnabled)
			sharpen_syqon_layout = QHBoxLayout()
			sharpen_syqon_layout.setSpacing(0)
			sharpen_syqon_layout.addWidget(create_aligned_label("Star"))
			sharpen_syqon_layout.addSpacing(10)
			sharpen_syqon_layout.addWidget(self.sharpen_syqon_star_strength)	
			sharpen_syqon_layout.addSpacing(50)
			sharpen_syqon_layout.addWidget(create_aligned_label("Nebula"))
			sharpen_syqon_layout.addSpacing(10)
			sharpen_syqon_layout.addWidget(self.sharpen_syqon_nebula_strength)
			sharpen_syqon_layout.addStretch()
			add_aligned_row(sharpen_form, self.sharpen_syqon_cb, sharpen_syqon_layout)
			scroll_layout.addWidget(sharpen_group)

			# --- 3. Denoising Group ---
			denoise_group = QGroupBox("3. Denoising")
			denoise_form = QFormLayout(denoise_group)
			self.denoise_cb = QCheckBox("Siril Denoise")
			self.denoise_cb.setFixedWidth(250)
			denoise_form.addRow(self.denoise_cb)
			
			self.denoise_dsa_cb = QCheckBox("Setiastro CC Denoise")
			self.denoise_dsa_aimodel = QComboBox()
			self.denoise_dsa_aimodel.addItems(['AI4', 'AI5'])
			self.denoise_dsa_aimodel.setFixedWidth(80)
			self.denoise_dsa_aimodel.setEnabled(False)
			self.denoise_dsa_mode = QComboBox()
			self.denoise_dsa_mode.addItems(['full', 'luminance'])
			self.denoise_dsa_mode.setFixedWidth(130)
			self.denoise_dsa_luma_amount = QLineEdit("0.5")
			self.denoise_dsa_luma_amount.setFixedWidth(40)
			self.denoise_dsa_color_amount = QLineEdit("0.5")
			self.denoise_dsa_color_amount.setFixedWidth(40)
			self.denoise_dsa_mode.setEnabled(False)
			self.denoise_dsa_luma_amount.setEnabled(False)
			self.denoise_dsa_color_amount.setEnabled(False)			
			self.denoise_dsa_cb.toggled.connect(self.update_denoise_dsa_options)
			self.denoise_dsa_aimodel.currentTextChanged.connect(self.update_denoise_dsa_options)
			denoise_dsa_layout = QHBoxLayout()
			denoise_dsa_layout.setSpacing(10)
			denoise_dsa_layout.addWidget(create_aligned_label("AI mode"))
			denoise_dsa_layout.addWidget(self.denoise_dsa_aimodel)
			denoise_dsa_layout.addWidget(create_aligned_label("Luma"))
			denoise_dsa_layout.addWidget(self.denoise_dsa_luma_amount)
			denoise_dsa_layout.addWidget(create_aligned_label("Color"))
			denoise_dsa_layout.addWidget(self.denoise_dsa_color_amount)
			denoise_dsa_layout.addWidget(create_aligned_label("Mode"))
			denoise_dsa_layout.addWidget(self.denoise_dsa_mode)
			denoise_dsa_layout.addStretch()
			add_aligned_row(denoise_form, self.denoise_dsa_cb, denoise_dsa_layout)

			self.denoise_syqon_cb = QCheckBox("Prism Denoise")
			self.denoise_syqon_strength = QLineEdit("100")
			self.denoise_syqon_strength.setFixedWidth(40)
			self.denoise_syqon_strength.setEnabled(False)
			self.denoise_syqon_cb.toggled.connect(self.denoise_syqon_strength.setEnabled)

			self.denoise_grax_cb = QCheckBox("GraXpert Denoise")
			self.denoise_grax_cb.setFixedWidth(185)
			self.denoise_grax_strength = QLineEdit("0.5")
			self.denoise_grax_strength.setFixedWidth(40)
			self.denoise_grax_strength.setEnabled(False)
			self.denoise_grax_cb.toggled.connect(self.denoise_grax_strength.setEnabled)

			denoise_divider = QFrame()
			denoise_divider.setFixedWidth(2)
			denoise_divider.setStyleSheet("background-color: #777;")

			denoise_syqon_layout = QHBoxLayout()
			denoise_syqon_layout.setSpacing(0)
			denoise_syqon_layout.addWidget(create_aligned_label("Strength"))
			denoise_syqon_layout.addSpacing(10)
			denoise_syqon_layout.addWidget(self.denoise_syqon_strength)
			denoise_syqon_layout.addSpacing(71)
			denoise_syqon_layout.addWidget(denoise_divider)
			denoise_syqon_layout.addSpacing(72)
			denoise_syqon_layout.addWidget(self.denoise_grax_cb)
			denoise_syqon_layout.addSpacing(10)
			denoise_syqon_layout.addWidget(create_aligned_label("Strength"))
			denoise_syqon_layout.addSpacing(10)
			denoise_syqon_layout.addWidget(self.denoise_grax_strength)
			denoise_syqon_layout.addStretch()
			add_aligned_row(denoise_form, self.denoise_syqon_cb, denoise_syqon_layout)
			scroll_layout.addWidget(denoise_group)

			# --- 4. Finalization Group ---
			final_group = QGroupBox("4. Stretch and/or Multiprocess")
			final_form = QFormLayout(final_group)
			self.autostretch_cb = QCheckBox("Autostretch (linked)")
			self.autostretch_cb.setFixedWidth(250)
			final_form.addRow(self.autostretch_cb)
			
			self.stretch_cb = QCheckBox("Statistical Stretch")
			self.stretch_hdr_amount = QLineEdit("0.15")
			self.stretch_hdr_knee = QLineEdit("0.75")
			self.stretch_boost_amount = QLineEdit("0.2")
			for w in [self.stretch_hdr_amount, self.stretch_hdr_knee, self.stretch_boost_amount]:
				w.setFixedWidth(40)
				w.setEnabled(False)
			self.stretch_cb.toggled.connect(self.stretch_hdr_amount.setEnabled)
			self.stretch_cb.toggled.connect(self.stretch_hdr_knee.setEnabled)
			self.stretch_cb.toggled.connect(self.stretch_boost_amount.setEnabled)
			stretch_layout = QHBoxLayout()
			stretch_layout.setSpacing(10)
			stretch_layout.addWidget(create_aligned_label("HDR"))
			stretch_layout.addWidget(self.stretch_hdr_amount)
			stretch_layout.addWidget(create_aligned_label("Knee"))
			stretch_layout.addWidget(self.stretch_hdr_knee)
			stretch_layout.addWidget(create_aligned_label("Boost"))
			stretch_layout.addWidget(self.stretch_boost_amount)
			stretch_layout.addStretch()
			add_aligned_row(final_form, self.stretch_cb, stretch_layout)

			self.multiprocess_cb = QCheckBox("Multiprocess directories")
			self.multiprocess_cb.setToolTip("Saves processed images in unique Processed_N directory")
			self.multiprocess_cb.setFixedWidth(250)
			final_form.addRow(self.multiprocess_cb)
			scroll_layout.addWidget(final_group)

			# --- Buttons ---
			self.button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
			self.button_box.accepted.connect(self.accept)
			self.button_box.rejected.connect(self.reject)
			main_layout.addWidget(self.button_box)

			# Initial UI updates
			self.update_sharpen_ssa_options()
			self.update_denoise_dsa_options()
		
		def update_sharpen_ssa_options(self, *_):
			enabled = self.sharpen_ssa_cb.isChecked()
			self.sharpen_ssa_aimodel.setEnabled(enabled)
			if not enabled:
				self.sharpen_ssa_mode.setEnabled(False)
				self.sharpen_ssa_stellar_amount.setEnabled(False)
				self.sharpen_ssa_non_stellar_amount.setEnabled(False)
				return
			if self.sharpen_ssa_aimodel.currentText() == 'AI5':
				self.sharpen_ssa_mode.setEnabled(False)
				self.sharpen_ssa_stellar_amount.setEnabled(True)
				self.sharpen_ssa_non_stellar_amount.setEnabled(True)
				return
			self.sharpen_ssa_mode.setEnabled(True)
			mode = self.sharpen_ssa_mode.currentText()
			if mode == 'Both':
				self.sharpen_ssa_stellar_amount.setEnabled(True)
				self.sharpen_ssa_non_stellar_amount.setEnabled(True)
			elif mode == 'Stellar Only':
				self.sharpen_ssa_stellar_amount.setEnabled(True)
				self.sharpen_ssa_non_stellar_amount.setEnabled(False)
			elif mode == 'Non-Stellar Only':
				self.sharpen_ssa_stellar_amount.setEnabled(False)
				self.sharpen_ssa_non_stellar_amount.setEnabled(True)

		def update_denoise_dsa_options(self, *_):
			enabled = self.denoise_dsa_cb.isChecked()
			self.denoise_dsa_aimodel.setEnabled(enabled)
			self.denoise_dsa_luma_amount.setEnabled(enabled)
			self.denoise_dsa_color_amount.setEnabled(enabled)
			self.denoise_dsa_mode.setEnabled(enabled and self.denoise_dsa_aimodel.currentText() == 'AI4')

		def on_spcc_toggled(self, checked):
			self.spcc_sensor.setEnabled(checked)
			self.osc_cb.setEnabled(checked)
			self.spcc_filter1.setEnabled(checked)
			self.spcc_filter2.setEnabled(checked)
			self.spcc_filter3.setEnabled(checked)
			if checked:
				self.spcc_sensor.clear()
				self.spcc_filter1.clear()
				self.spcc_filter2.clear()
				self.spcc_filter3.clear()
				try:
					oscsensors, monosensors, oscfilters, redfilters, bluefilters, greenfilters = get_sensors_filters()
				except Exception as e:
					QMessageBox.warning(self, "SPCC Error", f"Failed to load SPCC sensors/filters from Siril:\n{e}")
					self.spcc_cb.setChecked(False)
					return
				if self.osc_cb.isChecked():
					self.spcc_sensor.addItems(oscsensors)
					self.spcc_filter1.addItems(oscfilters)
				else:
					self.spcc_sensor.addItems(monosensors)
					self.spcc_filter1.addItems(redfilters)
					self.spcc_filter2.addItems(greenfilters)
					self.spcc_filter3.addItems(bluefilters)
		def get_values(self):
			return {
				"workdir": self.workdir_input.text(),
				"crop": self.crop_value.text().split() if self.crop_cb.isChecked() else None,
				"abe": [self.abe_npoints.text(), self.abe_polydegree.text(), self.abe_rbfsmooth.text()] if self.abe_cb.isChecked() else None,
				"agr": [self.agr_scale.text(), self.agr_smoothness.text(), self.agr_protect_threshold.text(), self.agr_protect_amount.text(), self.agr_downsample.text()] if self.agr_cb.isChecked() else None,				
				"bkg": self.bkg_smooth.text() if self.bkg_cb.isChecked() else None,
				"bkgGraX": self.bkg_grax_smooth.text() if self.bkg_grax_cb.isChecked() else None,
				"darkstar": [self.darkstar_aimodel.currentText(), self.darkstar_combine_factor.text()] if self.darkstar_cb.isChecked() else None,
				"denoise": self.denoise_cb.isChecked(),
				"denoiseSA": [self.denoise_dsa_aimodel.currentText(), self.denoise_dsa_luma_amount.text(), self.denoise_dsa_color_amount.text(), self.denoise_dsa_mode.currentText()] if self.denoise_dsa_cb.isChecked() else None,
				"denoiseGraX": self.denoise_grax_strength.text() if self.denoise_grax_cb.isChecked() else None,
				"denoisesyqon": self.denoise_syqon_strength.text() if self.denoise_syqon_cb.isChecked() else None,
				"multiprocess": self.multiprocess_cb.isChecked(),
				"sharpen": self.sharpen_cb.isChecked(),
				"sharpenGraX": [self.sharpen_grax_mode.currentText(), self.sharpen_grax_strength.text()] if self.sharpen_grax_cb.isChecked() else None,
				"sharpenSA": [self.sharpen_ssa_aimodel.currentText(), self.sharpen_ssa_stellar_amount.text(), self.sharpen_ssa_non_stellar_amount.text(), self.sharpen_ssa_mode.currentText()] if self.sharpen_ssa_cb.isChecked() else None,
				"sharpenSyQon": [self.sharpen_syqon_star_strength.text(), self.sharpen_syqon_nebula_strength.text()] if self.sharpen_syqon_cb.isChecked() else None,				
				"spcc": [self.spcc_sensor.currentText(), self.spcc_filter1.currentText(), self.spcc_filter2.currentText(), self.spcc_filter3.currentText(), 
						 'OSC' if self.osc_cb.isChecked() else 'mono'] if self.spcc_cb.isChecked() else None,
				"starless": [self.tilesize.text(), self.overlap.text(), self.starless_combine_factor.text()] if self.starless_cb.isChecked() else None,
				"starnet": [self.scale_factor.text(), self.stride.text(), self.starnet_combine_factor.text()] if self.starnet_cb.isChecked() else None,
				"autostretch": self.autostretch_cb.isChecked(),				
				"statstretch": [self.stretch_hdr_amount.text(), self.stretch_hdr_knee.text(), self.stretch_boost_amount.text()] if self.stretch_cb.isChecked() else None,
			}

	app = QApplication.instance() or QApplication(sys.argv)

	dark_stylesheet = """
		QWidget {
			background-color: #2b2b2b;
			color: #efefef;
		}
		QLineEdit, QTextEdit, QComboBox {
			background-color: #3b3b3b;
			color: #efefef;
			border: 1px solid #555;
			padding: 2px;
		}
		QPushButton {
			background-color: #4b4b4b;
			color: #efefef;
			border: 1px solid #555;
			padding: 5px;
			border-radius: 3px;
		}
		QPushButton:hover {
			background-color: #5b5b5b;
		}
		QPushButton:pressed {
			background-color: #3b3b3b;
		}
		QCheckBox {
			spacing: 5px;
		}
		QCheckBox::indicator {
			width: 15px;
			height: 15px;
			background-color: #3b3b3b;
			border: 1px solid #555;
		}
		QCheckBox::indicator:checked {
			background-color: #4b9ee3;
		}
	"""
	app.setStyleSheet(dark_stylesheet)

	dialog = ProcessingDialog()
	if dialog.exec():
		values = dialog.get_values()
		cli_args = []		
		
		if values["workdir"]:
			cli_args.extend(["-d", values["workdir"]])
		if values["crop"]:
			cli_args.extend(["-c"] + values["crop"])
		if values["abe"]:
			cli_args.extend(["-ab", values["abe"][0], values["abe"][1], values["abe"][2]])	
		if values["agr"]:
			cli_args.extend(["-ag", values["agr"][0], values["agr"][1], values["agr"][2], values["agr"][3], values["agr"][4]])			
		if values["bkg"]:
			cli_args.extend(["-b", values["bkg"]])
		if values["bkgGraX"]:
			cli_args.extend(["-bg", values["bkgGraX"]])
		if values["denoise"]:
			cli_args.append("-ds")
		if values["denoiseSA"]:
			ai_model, luma, color, mode = values["denoiseSA"]
			if ai_model == "AI5":
				cli_args.extend(["-dsa", ai_model, luma, color])
			else:
				cli_args.extend(["-dsa", ai_model, luma, color, mode])
		if values["denoiseGraX"]:
			cli_args.extend(["-dg", values["denoiseGraX"]])
		if values["denoisesyqon"]:
			cli_args.extend(["-dsy", values["denoisesyqon"]])			
		if values["sharpen"]:
			cli_args.append("-s")
		if values["sharpenSA"]:
			ai_model, stellar, non_stellar, mode = values["sharpenSA"]
			if ai_model == "AI5":
				cli_args.extend(["-ssa", ai_model, stellar, non_stellar])
			elif mode == "Non-Stellar Only":
				cli_args.extend(["-ssa", ai_model, "0", non_stellar, mode])
			elif mode == "Stellar Only":
				cli_args.extend(["-ssa", ai_model, stellar, "0", mode])
			else:
				cli_args.extend(["-ssa", ai_model, stellar, non_stellar, mode])		
		if values["sharpenGraX"]:
			cli_args.extend(["-sg", values["sharpenGraX"][0], values["sharpenGraX"][1]])
		if values["sharpenSyQon"]:
			cli_args.extend(["-ssy", values["sharpenSyQon"][0], values["sharpenSyQon"][1]])
		if values["darkstar"]:
			cli_args.extend(["-dk", values["darkstar"][0], values["darkstar"][1]])
		if values["starless"]:
			cli_args.extend(["-nsy", values["starless"][0], values["starless"][1], values["starless"][2]])
		if values["starnet"]:
			cli_args.extend(["-sn", values["starnet"][0], values["starnet"][1], values["starnet"][2]])
		if values["spcc"]:
			if values["spcc"][4] == 'OSC':
				cli_args.extend(["-cc", values["spcc"][0], values["spcc"][1]])
			else :
				cli_args.extend(["-cc", values["spcc"][0], values["spcc"][1], values["spcc"][2], values["spcc"][3]])
		if values["autostretch"]:
			cli_args.append("-as")
		if values["statstretch"]:
			cli_args.extend(["-ss", values["statstretch"][0], values["statstretch"][1], values["statstretch"][2]])
		if values["multiprocess"]:
			cli_args.append("-m")

		print(*cli_args)
		if main_logic(cli_args):
			msg_box = QMessageBox()
			msg_box.setIcon(QMessageBox.Icon.Information)
			msg_box.setText("Processing finished.")
			msg_box.setWindowTitle("Success")
			msg_box.exec()

# ==============================================================================	
# Main execution
# ==============================================================================	

def _require_args(flag, values, expected_len):
	if len(values) != expected_len:
		raise ValueError(f"{flag} requires {expected_len} argument(s), got {len(values)}")

def main_logic(argv):
	parser = argparse.ArgumentParser()
	parser.add_argument("-ab","--abe", nargs='+', action='append', help="AutoBGE, provide npoints, polydegree and rbfsmooth")
	parser.add_argument("-ag","--agr", nargs='+', action='append', help="AutoGradientRemoval, provide scale, smoothness, protect_threshold, protect_amount and downsample")
	parser.add_argument("-as","--autostretch", help="Siril autostretch (linked)" ,action="store_true")
	parser.add_argument("-b","--bkg", nargs='+', action='append', help="siril background extraction, provide smoothing 0.0-1.0")
	parser.add_argument("-bg","--bkgGraX", nargs='+', action='append', help="GraXpert background extraction, provide smoothing 0.0-1.0")
	parser.add_argument("-c","--crop", nargs='+', help="crop image by percentage, accepts multiple values for different crops")
	parser.add_argument("-cc","--spcc", nargs='+', help="spcc color calibration, provide sensor and filter(s) OSC or R, G & B, using quotes")
	parser.add_argument("-d","--workdir", nargs='+', help="set working directory")
	parser.add_argument("-dg","--denoiseGraX", nargs='+', action='append', help="denoise using GraXpert-AI, provide strength 0.0-1.0")
	parser.add_argument("-dk","--darkstar", nargs='+',action='append', help="denoise using GraXpert-AI, provide AI model AI# and star combine factor (0-1)")
	parser.add_argument("-ds","--denoise", help="run denoise" ,action="store_true")
	parser.add_argument("-dsa","--denoiseSA", nargs='+', action='append' ,help="run SASpro CC denoise, provide AI model AI#, luminance denoise strength (0.0-1.0), color denoise strength (0.0-1.0) and mode (full or luminance) AI4 only")
	parser.add_argument("-dsy","--denoiseSyQon", nargs='+', action='append' ,help="run Prism denoise, provide strength (0.0-100)")	
	parser.add_argument("-m","--multiprocess", help="saves processed images in unique Processed_N directory" ,action="store_true")	
	parser.add_argument("-nsy","--starless", nargs='+', help="Runs syqon starless to starless & starmask, provide tile-size, overlap and star combine factor (0-1)")
	parser.add_argument("-s","--sharpen", help="sharpen (deconvolution)" ,action="store_true")
	parser.add_argument("-sg","--sharpenGraX", nargs='+', action='append', help="sharpen (deconvolution) using GraXpert-AI, provide mode (both, object, stellar) and strength 0.0-1.0")
	parser.add_argument("-sn","--starnet", nargs=3, help="create starless & starmask, sharpen and/or denoise run on starless, then recombines. Provide scale factor (1 or 2), stride value (default 256) and star combine factor (0-1)", type = float)
	parser.add_argument("-ss","--statstretch", nargs='+', action='append', help="statistical stretch, provide HDR amount, HDR knee and boost amount")
	parser.add_argument("-ssa","--sharpenSA", nargs='+', action='append' ,help="run SASpro CC sharpen, provide AI model AI#, Stellar_amount and/or Non_stellar_amount and mode (Stellar Only,Non-Stellar Only,Both) AI4 only")	
	parser.add_argument("-ssy","--sharpenSyQon", nargs='+', action='append', help="sharpen (deconvolution) using SyQon Parallax, provide star sharpen (0-5) and nebula sharpen (0-2) levels")	
	parser.add_argument("-v","--version", help="print the version and exit",action="store_true")
	args = parser.parse_args(argv)

	if args.version:
		print('version ' + VERSION)
		sys.exit(0)

	original_images.clear()
	processed_images.clear()
	connected = False

	try:
		siril.connect()
		connected = True
		siril.cmd("requires", "1.3.6")
		siril.log("Running processing")
		workdir = args.workdir[0] if args.workdir else os.getcwd()
		siril.cmd("cd", f'"{workdir}"')
		siril.cmd("set32bits")
		siril.cmd("setext", "fit")

		os.chdir(workdir)
		for image in os.listdir():
			if image.endswith(FITS_EXTENSIONS):
				original_images.append(image)

		if args.crop:
			crop(workdir, args.crop)

		if args.spcc:
			spcc_sensor = args.spcc[0]
			if len(args.spcc) == 2:
				spcc(workdir, 'OSC', spcc_sensor, oscfilter=args.spcc[1])
			elif len(args.spcc) == 4:
				spcc(workdir, 'mono', spcc_sensor, rfilter=args.spcc[1], gfilter=args.spcc[2], bfilter=args.spcc[3])
			else:
				raise ValueError("spcc needs 2 args for OSC or 4 args for mono")

		if args.abe:
			for n in args.abe:
				_require_args("--abe", n, 3)
				abe(workdir, n[0], n[1], n[2])

		if args.agr:
			for n in args.agr:
				_require_args("--agr", n, 5)
				agr(workdir, n[0], n[1], n[2], n[3], n[4])

		if args.bkg:
			for n in args.bkg:
				_require_args("--bkg", n, 1)
				bkg(workdir, n[0])

		if args.bkgGraX:
			for n in args.bkgGraX:
				_require_args("--bkgGraX", n, 1)
				bkg_GraX(workdir, n[0])

		if args.sharpen:
			sharpen(workdir)

		if args.sharpenGraX:
			for n in args.sharpenGraX:
				_require_args("--sharpenGraX", n, 2)
				sharpen_GraX(workdir, n[0], n[1])

		if args.sharpenSyQon:
			for n in args.sharpenSyQon:
				_require_args("--sharpenSyQon", n, 2)
				sharpenSyQon(workdir, n[0], n[1])

		if args.sharpenSA:
			for n in args.sharpenSA:
				if not n:
					raise ValueError("--sharpenSA requires arguments")
				ai_model = n[0]
				if ai_model == 'AI4':
					if len(n) == 3 and n[2] in ('Stellar Only', 'Non-Stellar Only'):
						mode = n[2]
						stellar_amount = n[1] if mode == 'Stellar Only' else '0'
						non_stellar_amount = n[1] if mode == 'Non-Stellar Only' else '0'
					elif len(n) == 4:
						mode = n[3]
						if mode == 'Both':
							stellar_amount, non_stellar_amount = n[1], n[2]
						elif mode == 'Non-Stellar Only':
							stellar_amount, non_stellar_amount = '0', n[2]
						elif mode == 'Stellar Only':
							stellar_amount, non_stellar_amount = n[1], '0'
						else:
							raise ValueError("Mode needs to be either Both, Stellar Only or Non-Stellar Only")
					else:
						raise ValueError("--sharpenSA with AI4 requires 4 arguments: AI4 <stellar> <non_stellar> <mode>")
				elif ai_model == 'AI5':
					_require_args("--sharpenSA AI5", n, 3)
					stellar_amount, non_stellar_amount = n[1], n[2]
					mode = 'Both'
				else:
					raise ValueError("AI model AI4 or AI5 needed")
				sharpen_SA(workdir, ai_model, mode, stellar_amount, non_stellar_amount)

		if args.denoise:
			denoise(workdir)

		if args.denoiseSA:
			for n in args.denoiseSA:
				if not n:
					raise ValueError("--denoiseSA requires arguments")
				ai_model = n[0]
				if ai_model == 'AI4':
					_require_args("--denoiseSA AI4", n, 4)
					luma_amount, color_amount, mode = n[1], n[2], n[3]
				elif ai_model == 'AI5':
					_require_args("--denoiseSA AI5", n, 3)
					luma_amount, color_amount, mode = n[1], n[2], 'full'
				else:
					raise ValueError("AI model AI4 or AI5 needed")
				denoise_SA(workdir, ai_model, mode, luma_amount, color_amount)

		if args.denoiseGraX:
			for n in args.denoiseGraX:
				_require_args("--denoiseGraX", n, 1)
				denoise_GraX(workdir, n[0])

		if args.denoiseSyQon:
			for n in args.denoiseSyQon:
				_require_args("--denoiseSyQon", n, 1)
				denoise_SyQon(workdir, n[0])

		if args.starnet:
			starnet(workdir, args.starnet[0], args.starnet[1])

		if args.starless:
			_require_args("--starless", args.starless, 3)
			starless(workdir, args.starless[0], args.starless[1])

		if args.darkstar:
			for n in args.darkstar:
				_require_args("--darkstar", n, 2)
				darkstar(workdir, n[0])
			
		if args.starnet or args.starless or args.darkstar:
			if args.starnet:
				combine_factor = args.starnet[2]
			elif args.starless:
				combine_factor = args.starless[2]
			else:
				combine_factor = args.darkstar[-1][1]
			pixelmath(workdir, combine_factor)

		if args.autostretch:
			autostretch(workdir)

		if args.statstretch:
			for n in args.statstretch:
				_require_args("--statstretch", n, 3)
				statstretch(workdir, n[0], n[1], n[2])

		if args.multiprocess:
			multiprocess(workdir)

		return True

	except Exception as e:
		print("\n**** ERROR *** " + str(e) + "\n")
		if 'QApplication' in globals() and QApplication.instance():
			msg_box = QMessageBox()
			msg_box.setIcon(QMessageBox.Icon.Critical)
			msg_box.setText("An error occurred during processing.")
			msg_box.setInformativeText(str(e))
			msg_box.setWindowTitle("Error")
			msg_box.exec()
		return False
	finally:
		if connected:
			siril.disconnect()
			
if __name__ == '__main__':
	siril = s.SirilInterface()

	if len(sys.argv) == 1:
		run_gui()
	else:
		if not main_logic(sys.argv[1:]):
			sys.exit(1)
