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
// Predicted semantic label volume: single-channel 3D TIFF, same (Z,Y,X) shape and
// resolution as the currently-open image, values 0=background, 1=Mitochondria, 2=Nucleus.
// Must be run with the corresponding raw image open as the current QuPath image.
def predictionPath   = "D:/gitrepos/mito-exm-render/data_tom20/predictions/nmat_nhs_tom20_2_airyscanprocessing-1_pred_filtered.tif"
def classNames        = [1: 'Mitochondria', 2: 'Nucleus']
double downsample     = 1.0
double minDiameterPixels = 2   // drops single/few-pixel noise; tune per prediction quality
// ─────────────────────────────────────────────────────────────────────────────

def imageData = getCurrentImageData()
def hierarchy = imageData.getHierarchy()
def server    = imageData.getServer()

def prediction = IJ.openImage(predictionPath)
if (prediction == null)
    throw new RuntimeException("Could not open prediction file: ${predictionPath}")

if (prediction.getWidth() != server.getWidth() || prediction.getHeight() != server.getHeight()
        || prediction.getNSlices() != server.nZSlices()) {
    throw new RuntimeException(
        "Prediction dimensions ${prediction.getWidth()}x${prediction.getHeight()}x${prediction.getNSlices()} " +
        "don't match the currently open image ${server.getWidth()}x${server.getHeight()}x${server.nZSlices()} " +
        "— make sure the raw image this prediction was made on is the one currently open."
    )
}

def calibration = prediction.getCalibration()
def nSlices = prediction.getNSlices()
def allAnnotations = []

for (z in 0..<nSlices) {
    prediction.setSlice(z + 1)   // ImageJ slices are 1-indexed
    def plane = ImagePlane.getPlane(z, 0)

    classNames.each { labelValue, className ->
        def ip = prediction.getProcessor()
        ip.setThreshold(labelValue, labelValue, ImageProcessor.NO_LUT_UPDATE)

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
            println "z=${z} ${className}: 0 objects"
            return
        }
        rm.setVisible(false)
        def roiList = rm.getRoisAsArray()
        rm.close()

        def pathClass = PathClass.getInstance(className)
        roiList.each { roiIJ ->
            def roi = IJTools.convertToROI(roiIJ, calibration, downsample, plane)
            allAnnotations << PathObjects.createAnnotationObject(roi, pathClass)
        }
        println "z=${z} ${className}: ${roiList.length} object(s)"
    }
}

hierarchy.addObjects(allAnnotations)
println "Added ${allAnnotations.size()} annotation(s) from '${predictionPath}'."
