import qupath.lib.regions.RegionRequest

// ── Configuration ────────────────────────────────────────────────────────────
// Mito 3D z-stack export for exmseg's mito_3d_border model. Native resolution
// (no downsample -- mito's native minor axis is already ~20-22px, matching
// the VEM-literature target, so it needs little/no downsampling) with a
// border class so touching/adjacent mitochondria separate correctly via
// connected-components downstream instead of being merged by naive 3D CC.
double downsample = 1.0

int    borderThickness  = 2   // pixels at this export's own (native) resolution
int    borderLabelValue = 2   // 1 = interior, 2 = border
// ─────────────────────────────────────────────────────────────────────────────

def targetClassName = 'Mitochondria'

def imageData = getCurrentImageData()
def server    = imageData.getServer()

def outputDir = buildFilePath(PROJECT_BASE_DIR, 'export_semantic_zstack', 'mitochondria')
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
        .lineThickness(borderThickness)
        .setBoundaryLabel(targetClassName + ' border', borderLabelValue)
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

println "Mito export complete: ${nSlices} slice(s) saved to '${outputDir}'."
