import qupath.lib.regions.RegionRequest

// ── Configuration ────────────────────────────────────────────────────────────
double downsample = 1.0

// Background is always 0
// Explicit colors avoid falling back to PathClass.getColor(), which is null
// for classes that were never assigned a display color in the project.
def classNames  = ['Mitochondria', 'Nucleus']
def classColors = [ColorTools.packRGB(255, 165, 0), ColorTools.packRGB(100, 149, 237)]
// ─────────────────────────────────────────────────────────────────────────────

def imageData = getCurrentImageData()
def server    = imageData.getServer()

def outputDir = buildFilePath(PROJECT_BASE_DIR, 'export_semantic')
mkdirs(outputDir)

def labelDir = buildFilePath(outputDir, 'labels')
mkdirs(labelDir)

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
        .multichannelOutput(false)

    classNames.eachWithIndex { className, i ->
        labelBuilder.addLabel(className, i + 1, classColors[i])
    }

    labelBuilder.useFilter(p ->
        p.isAnnotation() &&
        p.getROI().getImagePlane().getZ() == zSlice &&
        p.getROI().getImagePlane().getT() == t
    )

    def labelServer = labelBuilder.build()

    def zPadded = String.format('%03d', zSlice)
    def pathLabel = buildFilePath(labelDir, "${name}_z${zPadded}.ome.tif")

    writeImageRegion(labelServer, region, pathLabel)
}

println "Export complete: ${nSlices} slice(s) saved to '${outputDir}'."
