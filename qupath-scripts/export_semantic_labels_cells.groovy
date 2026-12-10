import qupath.lib.regions.RegionRequest

// ── Configuration ────────────────────────────────────────────────────────────
// Exports a per-cell instance mask, one label value per "valid cell" outline
// annotation (classes named Cell1, Cell2, Cell3, ... -- draw one such
// annotation per cell you want to keep in the analysis, covering roughly its
// full extent with some margin; imprecise outlines are fine, see
// assign_instances_to_cells() in exm-mito-analysis mitoexm/segmentation.py for how overlap is
// resolved downstream). Unlike the organelle exports, this is a MASKING layer
// applied on top of already-predicted mito/nucleus instances, not training
// data -- so it's exported at native resolution (downsample=1.0) to align
// pixel-for-pixel with those predictions, and no paired raw image is needed.
//
// Auto-discovers every "CellN" class actually used in this image, so it
// exports all cells in one pass regardless of how many there are -- no need
// to run this once per cell the way the per-organelle scripts run once per
// organelle.
double downsample = 1.0
// ─────────────────────────────────────────────────────────────────────────────

def imageData = getCurrentImageData()
def server    = imageData.getServer()

def cellClasses = getAnnotationObjects()
    .collect { it.getPathClass() }
    .findAll { it != null && it.getName().matches(/Cell\d+/) }
    .unique()
    .sort { a, b -> (a.getName().replaceAll(/\D/, '') as Integer) <=> (b.getName().replaceAll(/\D/, '') as Integer) }

if (cellClasses.isEmpty()) {
    println "No Cell1/Cell2/... annotations found in this image -- nothing to export."
    return
}

def classValues = [:]
cellClasses.eachWithIndex { pc, i -> classValues[pc.getName()] = i + 1 }
println "Found ${cellClasses.size()} cell class(es): ${classValues}"

def outputDir = buildFilePath(PROJECT_BASE_DIR, 'export_semantic_cells')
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

    cellClasses.each { pc -> labelBuilder.addLabel(pc.getName(), classValues[pc.getName()]) }

    labelBuilder.useFilter(p ->
        p.isAnnotation() &&
        cellClasses.contains(p.getPathClass()) &&
        p.getROI().getImagePlane().getZ() == zSlice &&
        p.getROI().getImagePlane().getT() == t
    )

    def labelServer = labelBuilder.build()

    def zPadded = String.format('%03d', zSlice)
    def pathLabel = buildFilePath(labelDir, "${name}_z${zPadded}.ome.tif")
    writeImageRegion(labelServer, region, pathLabel)
}

println "Export complete: ${nSlices} slice(s) saved to '${outputDir}'. Cell -> value mapping: ${classValues}"
