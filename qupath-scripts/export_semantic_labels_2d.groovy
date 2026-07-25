import qupath.lib.regions.RegionRequest

// ── Configuration ────────────────────────────────────────────────────────────
// Run this script once PER ORGANELLE, with its own downsample/border settings.
// Unlike export_semantic_labels_zstack.groovy (both organelles combined in one
// export at one resolution), mito and nucleus need genuinely different working
// resolutions (mito's native minor axis is already ~20-22px -- little/no
// downsampling; nucleus's native diameter is ~400px -- heavy downsampling), so
// each gets its own run of this script.
def targetClassName = 'Mitochondria'   // 'Mitochondria' or 'Nucleus'
double downsample   = 1.0              // ~1.0 for mito; sweep 3.0-6.0 for nucleus

// Border/edge label: separates touching/adjacent instances via connected-
// components after removing border pixels downstream. Only meaningful for
// mito (nuclei aren't expected to touch) -- see project memory for why.
// lineThickness is in pixels AT THIS EXPORT'S OWN (downsampled) resolution,
// so a fixed thickness stays proportionally correct regardless of downsample.
boolean includeBorder  = true
int     borderThickness = 2
int     borderLabelValue = 2           // 1 = interior, 2 = border (mito); nucleus has no border, interior=1 only
// ─────────────────────────────────────────────────────────────────────────────

def imageData = getCurrentImageData()
def server    = imageData.getServer()

def organelleSlug = targetClassName.toLowerCase()
def outputDir = buildFilePath(PROJECT_BASE_DIR, 'export_semantic_2d', organelleSlug)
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

    if (includeBorder) {
        labelBuilder
            .lineThickness(borderThickness)
            .setBoundaryLabel(targetClassName + ' border', borderLabelValue)
    }

    labelBuilder.multichannelOutput(false)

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

    // Paired raw-image export at the SAME downsample, so image/label pairs are
    // pixel-aligned without needing to replicate QuPath's resampling in Python.
    writeImageRegion(labelServer, region, pathLabel)
    writeImageRegion(server, region, pathImage)
}

println "Export complete: ${nSlices} slice(s) saved to '${outputDir}'."
