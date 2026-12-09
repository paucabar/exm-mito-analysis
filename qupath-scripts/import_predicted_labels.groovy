import ij.IJ
import ij.ImagePlus
import ij.measure.Measurements
import ij.measure.ResultsTable
import ij.plugin.filter.ParticleAnalyzer
import ij.plugin.frame.RoiManager
import ij.process.ImageProcessor
import qupath.imagej.tools.IJTools
import qupath.lib.objects.PathObjects
import qupath.lib.objects.classes.PathClass
import qupath.lib.regions.ImagePlane

// ── Configuration ────────────────────────────────────────────────────────────
// Imports model-predicted mito/nucleus semantic labels as annotations, as a
// starting point for manual curation, into whichever image is currently
// open -- no path to edit. Safe to run via "Run for project" across the
// whole project in one go: images with no entry below, or with no matching
// prediction files, are skipped; images that already have any
// Mitochondria/Nucleus annotation are skipped too (never touches real GT).
//
// Add an entry here (raw image name -> prediction prefix) whenever a new
// image gets a fresh prediction -- that's the only thing that ever needs
// updating, never an absolute path.
def predictionPrefixes = [
    "BN_NHSesterStarred_Tom20488_1_Airyscan Processing": "bn1",
    "BN_NHSesterStarred_Tom20488_3_Airyscan Processing": "bn3",
    "NBMP_TOM20_3_Airyscan Processing":                  "nbmp3",
    "Nmat_NHS_TOM20_2_airyscanprocessing":                "nmat2v2",
]
// NBMP_TOM20_2 removed 2026-07-31 -- reannotated, now real GT (already
// protected by the "skip if Mitochondria/Nucleus annotations exist" check
// below regardless, but no reason to keep it listed as a prediction target).

// Set to the folder holding the exmseg prediction TIFFs.
def predDir = "/path/to/mito-exm-render/data_tom20/predictions"
// fileSuffix -> [className, lowThreshold, highThreshold]. Mito predictions
// are border-aware (0=bg, 1=interior, 2=border) -- interior-only (1) on
// purpose: including the border (2) would re-fuse touching objects the
// border was specifically there to keep separated, trading a ~1px erosion
// per object for objects that stay split (preferred over merged blobs that
// then need manual re-splitting). Nucleus predictions are plain binary (0/1).
def classNames = [
    "mito3d_semantic": ["Mitochondria", 1, 1],
    "nucleus3d":        ["Nucleus", 1, 1],
]
double minDiameterPixels = 2   // drops single/few-pixel noise; tune per prediction quality
// ─────────────────────────────────────────────────────────────────────────────

def imageData = getCurrentImageData()
def hierarchy = imageData.getHierarchy()
def server    = imageData.getServer()
def imageName = server.getMetadata().getName().replaceFirst(/\.[^.]+$/, '')

def prefix = predictionPrefixes[imageName]
if (prefix == null) {
    println "SKIP '${imageName}': no prediction registered for this image"
    return
}

def alreadyCurated = hierarchy.getAnnotationObjects().any {
    def cls = it.getPathClass()?.toString()
    cls == "Mitochondria" || cls == "Nucleus"
}
if (alreadyCurated) {
    println "SKIP '${imageName}': already has Mitochondria/Nucleus annotations -- not touching existing curation"
    return
}

def allAnnotations = []

classNames.each { fileSuffix, classSpec ->
    def (className, lowThresh, highThresh) = classSpec
    // Prefer the filtered version (real 3D min-volume + nucleus solidity
    // filters applied, matching the main GT pipeline -- see
    // filter_predictions_for_curation.py, 2026-07-31) when present; falls
    // back to the raw prediction otherwise so this still works for any
    // future prefix that hasn't been filtered yet.
    def filteredPath = "${predDir}/${prefix}_${fileSuffix}_filtered.tif"
    def rawPath = "${predDir}/${prefix}_${fileSuffix}.tif"
    def predictionFile = new File(filteredPath)
    def predictionPath = filteredPath
    if (!predictionFile.exists()) {
        predictionFile = new File(rawPath)
        predictionPath = rawPath
    }
    if (!predictionFile.exists()) {
        println "SKIP ${className}: no prediction file at ${filteredPath} or ${rawPath}"
        return
    }
    println "${className}: using ${predictionFile.name}"

    def prediction = IJ.openImage(predictionPath)
    if (prediction == null) {
        println "SKIP ${className}: could not open ${predictionPath}"
        return
    }

    if (prediction.getNSlices() != server.nZSlices()) {
        println "SKIP ${className}: Z mismatch (prediction ${prediction.getNSlices()} vs image ${server.nZSlices()}) -- ${predictionPath}"
        return
    }
    // Computed, not assumed -- a prediction saved at a different XY resolution
    // than the raw image (e.g. a downsampled nucleus model output) is handled
    // correctly either way, rather than silently misplacing every ROI.
    double downsample = server.getWidth() / (double) prediction.getWidth()
    if (Math.abs(server.getWidth() / downsample - prediction.getWidth()) > 0.5 ||
        Math.abs(server.getHeight() / downsample - prediction.getHeight()) > 0.5) {
        println "SKIP ${className}: XY size ${prediction.getWidth()}x${prediction.getHeight()} doesn't evenly " +
                "match image ${server.getWidth()}x${server.getHeight()} at any consistent downsample -- ${predictionPath}"
        return
    }
    println "${className}: downsample=${downsample} (prediction ${prediction.getWidth()}x${prediction.getHeight()}, " +
            "image ${server.getWidth()}x${server.getHeight()})"

    def calibration = prediction.getCalibration()
    def pathClass = PathClass.getInstance(className)
    def nSlices = prediction.getNSlices()

    for (z in 0..<nSlices) {
        prediction.setSlice(z + 1)   // ImageJ slices are 1-indexed
        def plane = ImagePlane.getPlane(z, 0)

        def ip = prediction.getProcessor()
        ip.setThreshold(lowThresh, highThresh, ImageProcessor.NO_LUT_UPDATE)

        double minSize = Math.PI * Math.pow(minDiameterPixels / 2.0, 2)
        def binaryMask = new ImagePlus("mask_z${z}_${className}", ip.createMask())

        def rt = new ResultsTable()
        int options = ParticleAnalyzer.SHOW_MASKS + ParticleAnalyzer.ADD_TO_MANAGER + ParticleAnalyzer.COMPOSITE_ROIS
        def pa = new ParticleAnalyzer(options, Measurements.AREA, rt, minSize, Double.POSITIVE_INFINITY, 0, 1)
        def maskIp = binaryMask.getProcessor()
        maskIp.setBinaryThreshold()
        pa.setHideOutputImage(true)
        pa.analyze(binaryMask, maskIp)

        def rm = RoiManager.getInstance()
        if (rm == null || rm.getCount() == 0) {
            continue
        }
        rm.setVisible(false)
        def roiList = rm.getRoisAsArray()
        rm.close()

        roiList.each { roiIJ ->
            def roi = IJTools.convertToROI(roiIJ, calibration, downsample, plane)
            allAnnotations << PathObjects.createAnnotationObject(roi, pathClass)
        }
        println "  z=${z}: ${roiList.length} object(s)"
    }
    prediction.close()
}

hierarchy.addObjects(allAnnotations)
println "Added ${allAnnotations.size()} annotation(s) to '${imageName}' from prefix '${prefix}'."
