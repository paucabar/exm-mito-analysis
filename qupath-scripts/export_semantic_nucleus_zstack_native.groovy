import qupath.lib.regions.RegionRequest

// ── Configuration ────────────────────────────────────────────────────────────
// Nucleus 3D z-stack export at NATIVE resolution -- for building
// exm-mito-analysis's exmseg_data GT folders (image.tif + labels/{mito,nucleus}.tif
// all sharing the same shape), NOT for exmseg-2d training (that pipeline uses
// export_semantic_nucleus_zstack.groovy's downsample=3.0 output, left
// untouched -- this script writes to a separate 'nucleus_native' folder so
// nothing gets overwritten).
double downsample = 1.0
// ─────────────────────────────────────────────────────────────────────────────

def targetClassName = 'Nucleus'

def imageData = getCurrentImageData()
def server    = imageData.getServer()

def outputDir = buildFilePath(PROJECT_BASE_DIR, 'export_semantic_zstack', 'nucleus_native')
mkdirs(outputDir)
def labelDir = buildFilePath(outputDir, 'labels')
mkdirs(labelDir)
def imageDir = buildFilePath(outputDir, 'images')
mkdirs(imageDir)

def width   = server.getWidth()
def height  = server.getHeight()
def nSlices = server.nZSlices()
def t       = 0

def name = GeneralTools.getNameWithoutExtension(server.getMetadata().getName())

for (zSlice = 0; zSlice < nSlices; zSlice++) {
    println "Z-slice: $zSlice"

    def region = RegionRequest.createInstance(server.getPath(), downsample, 0, 0, width, height, zSlice, t)

    def labelBuilder = new LabeledImageServer.Builder(imageData)
        .backgroundLabel(0, ColorTools.BLACK)
        .downsample(downsample)
        .useAnnotations()
        .addLabel(targetClassName, 1)
        .multichannelOutput(false)

    labelBuilder.useFilter(p ->
        p.isAnnotation() &&
        p.getPathClass() == getPathClass(targetClassName) &&
        p.getROI().getImagePlane().getZ() == zSlice &&
        p.getROI().getImagePlane().getT() == t
    )

    def labelServer = labelBuilder.build()

    def zPadded = String.format('%03d', zSlice)
    def pathLabel = buildFilePath(labelDir, "${name}_z${zPadded}.ome.tif")
    def pathImage = buildFilePath(imageDir, "${name}_z${zPadded}.ome.tif")

    // Paired raw-image export at the SAME downsample -- keeps image/label
    // pixel-aligned without replicating QuPath's own resampling in Python.
    writeImageRegion(labelServer, region, pathLabel)
    writeImageRegion(server, region, pathImage)
}

println "Nucleus (native-res) export complete: ${nSlices} slice(s) saved to '${outputDir}'."
