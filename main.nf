// ----------------------------------------------------
// -- Pipeline parameters
// ----------------------------------------------------
params.data_root           = "${baseDir}/data/LifeCanvas_Raw"
params.results_root        = "${baseDir}/results"
params.datasets            = ["G5111-S4", "G5182-S1", "G5217-S5"]
params.channels            = ["488nm_NeuN", "647nm_cFOS", "561nm_tdTomato"]
params.voxel_size          = "4.0,1.8,1.8"
params.chunk_size          = "32,128,128"

// -- Parameters for Atlas Warping
params.atlas_results_root  = "${params.results_root}/03_Atlas_Space_Warped_ZarrV2"
params.reg_base            = "${baseDir}/data/LifeCanvas_Analysis/Treier Json Detection 05062022"
params.atlas_scale         = "1.0,1.0,1.0"
params.registration_scale  = "10.0,10.0,10.0"
params.atlas_out_name      = "scale10.zarr"
params.atlas_chunks        = "128,256,256"

// -- Parameters for Atlas Creation
params.atlas_nrrd          = "${baseDir}/data/annotation_10.nrrd"
params.atlas_zarr_path     = "${params.results_root}/02_Atlas_Zarr/atlas_ccf_2p5um.zarr"
params.atlas_upsample      = "4,4,4"
params.atlas_base_voxel    = "10,10,10"   // voxel size of the input Allen annotation_10.nrrd
params.atlas_voxel_um      = "2.5,2.5,2.5" // voxel size (z,y,x, um) of the upsampled atlas and of the warped data (base voxel / upsample)
params.atlas_chunk_size    = "64,256,256"
params.neuroglancer_atlas_dir = "${params.results_root}/12_Neuroglancer_Atlas"   // label pyramid with region gaps + region names for Neuroglancer

// -- Parameters for Render Steps
params.render_axes         = ['X', 'Y', 'Z']
params.render_out_dir      = "${params.results_root}/04_Atlas_Space_Slices"
params.render_csv          = "${baseDir}/data/structure_tree_safe_2017.csv"
params.crop_region         = "HY"
params.border_thickness    = 1
params.text_size           = 12

params.metrics_dir         = "${params.results_root}/08_Metrics"
params.metrics_plot_dir    = "${params.results_root}/09_Metrics_Plots"

// -- Parameters for Video Step
params.video_out_dir       = "${params.results_root}/05_Atlas_Space_Slices_Videos"
params.video_framerate     = 25
params.video_crf           = 18

// -- Parameters for Projections Step
params.projection_out_dir  = "${params.results_root}/08_Atlas_Space_Projections"
params.projection_regions  = "DMH,PH,TU,TM" // Regions to generate projections for

// -- Parameters for BVV Volume Rendering
params.bvv_rendering_out_dir = "${params.results_root}/10_BVV_Volume_Rendering"
params.bvv_regions          = ["TU"] // Regions to render
params.bvv_channels         = ["tdTomato"] // Channels to render (must match params.channels names)
params.bvv_colors           = ["white"] // Colors for channels
// Dataset to use for BVV rendering (default: first dataset)
params.bvv_dataset          = params.datasets[0]
params.bvv_view_states_dir  = "${params.results_root}/11_BVV_View_States" // Directory for generated view states
params.bvv_frames           = 10 // Number of frames to render
params.bvv_project_path     = "${baseDir}/src/java/url-viewer-bvv" // Path to BVV Gradle project

// --- Parameters for Comparison Videos ---
params.comparison_out_dir            = "${params.results_root}/06_Atlas_Space_Video_Comparisons"
params.comparison_atlas_overlay_dir  = "${params.results_root}/07_Atlas_Space_Video_Comparisons_Atlas"
params.comparison_sbs_dir            = "${params.results_root}/07_Atlas_Space_Video_Side_by_Side_Atlas"
params.video_comp_fontsize           = 62
params.dataset_names                 = ["BsxKO", "BsxQ159K", "BsxWT"] // Must match order of params.datasets
params.dataset_map                   = ['G5111-S4': 'BsxKO', 'G5182-S1': 'BsxQ159K', 'G5217-S5': 'BsxWT']

params.atlas_overlay_threshold = 0.08

params.axis_to_plane  = ['X':'coronal', 'Y':'transverse', 'Z':'sagittal']
params.dataset_colors = ['BsxKO':'cyan', 'BsxQ159K':'magenta', 'BsxWT':'yellow']

// ----------------------------------------------------
// -- Workflow
// ----------------------------------------------------

workflow {

    // --- Atlas Creation ---
    def ch_atlas_from_process = create_atlas_zarr( file(params.atlas_nrrd) )
    def ch_existing_atlas     = Channel.value( file(params.atlas_zarr_path) )
                                       .filter { p -> p.exists() }
    def ch_atlas              = ch_atlas_from_process.mix( ch_existing_atlas )

    // --- Common input channels ---
    def ch_datasets = Channel.from(params.datasets)
    def ch_axes     = Channel.from(params.render_axes)
    def ch_csv      = Channel.value( file(params.render_csv) )

    // --- Atlas volumes for the Neuroglancer views ---
    atlas_neuroglancer( ch_atlas.first(), ch_csv )

    // --- OME-Zarr Conversion ---
    ch_data = ch_datasets
        .map { d ->
            def channel_paths = params.channels.collect { ch -> file("${params.data_root}/${d}/${ch}") }
            [ d, channel_paths ]
        }

    ome_zarr_conversion(ch_data)

    def ch_existing_ome = ch_datasets
        .map    { d -> tuple(d, file("${params.results_root}/01_OME-ZARR_Conversion/${d}.ome.zarr")) }
        .filter { d, p -> p.exists() }

    def ch_ome_for_warp = ch_existing_ome.mix( ome_zarr_conversion.out )

    // --- Atlas Warping ---
    warp_to_atlas( ch_ome_for_warp.combine(ch_atlas) )

    def ch_existing_warped = ch_datasets
        .map    { d -> tuple(d, file("${params.atlas_results_root}/${d}/${params.atlas_out_name}")) }
        .filter { d, p -> p.exists() }

    def ch_warped_final = warp_to_atlas.out.mix( ch_existing_warped )

    // --- Render warped data slices ---
    def ch_render_in = ch_warped_final
        .combine(ch_axes)
        .combine(ch_atlas)
        .combine(ch_csv)

    def ch_rendered = render_data_slices( ch_render_in )

    def ch_existing_slices = ch_datasets
        .combine(ch_axes)
        .map    { d, a -> tuple(d, a, file("${params.render_out_dir}/${d}/${a}")) }
        .filter { d, a, p -> p.exists() }

    def ch_slices = ch_rendered.mix( ch_existing_slices )

    // --- Render atlas borders for atlas videos ---
    def ch_atlas_borders_in = ch_axes
        .combine(ch_atlas)
        .combine(ch_csv)

    def ch_atlas_borders_out = render_atlas_borders( ch_atlas_borders_in )

    def ch_existing_atlas_slices = ch_axes
        .map    { a -> tuple(a, file("${params.render_out_dir}/${params.crop_region}_borders/${a}")) }
        .filter { a, p -> p.exists() }

    def ch_atlas_slices = ch_atlas_borders_out.mix( ch_existing_atlas_slices )

    // --- Generate Masked Projections ---
    def ch_projections_in = ch_warped_final
        .combine(ch_atlas)
        .combine(ch_csv)

    generate_masked_projections( ch_projections_in )

    def ch_proj_dirs_new = generate_masked_projections.out.map { ds, p -> p }

    // … or if projections already exist on disk
    def ch_proj_dirs_existing = Channel
      .from(params.datasets)
      .map    { d -> file("${params.projection_out_dir}/${d}") }
      .filter { it.exists() }

    // run once after either source closes
    def ch_proj_ready = ch_proj_dirs_new.mix(ch_proj_dirs_existing).collect()

    assemble_projection_panels( ch_proj_ready )

    def ch_metrics_trigger = ch_proj_ready.map { 1 }.collect()
    plot_metrics( ch_metrics_trigger )

    // --- Plane & channel helpers ---
    // use params.axis_to_plane everywhere
    def slugify  = { s -> s.replaceAll(/[^A-Za-z0-9._-]+/, "_") }

    def ch_channel_info = Channel
      .from(0 ..< params.channels.size())
      .map { i -> tuple(i, params.channels[i], slugify(params.channels[i])) }

    // --- Create data videos (with plane + channel names) ---
    def ch_slices_plane = ch_slices.map { d, a, p -> tuple(d, a, params.axis_to_plane[a], p) }

    // (dataset, axis, plane, slices_dir, ch_index, ch_name, ch_slug)
    def ch_videos_in = ch_slices_plane
      .combine(ch_channel_info)
      .map { d, a, plane, slices_dir, ch_idx, ch_name, ch_slug ->
        tuple(d, a, plane, slices_dir, ch_idx, ch_name, ch_slug)
      }

    create_videos( ch_videos_in )

    // Existing data videos discovered by expectation
    def ch_existing_videos = Channel.from(params.datasets)
      .combine(Channel.from(params.render_axes))
      .combine(Channel.from(0 ..< params.channels.size()))
      .map { d, a, i ->
        def plane   = params.axis_to_plane[a]
        def ch_name = params.channels[i]
        def ch_slug = slugify(ch_name)
        def p = file("${params.video_out_dir}/${d}_${plane}_${params.crop_region}_${ch_slug}.mp4")
        // SAME 7-field shape as create_videos.out:
        tuple(d, a, plane, i, ch_name, ch_slug, p)
      }
      .filter { d, a, plane, idx, ch_name, ch_slug, p -> p.exists() }

    // Mix new and existing data videos
    def ch_videos = create_videos.out.mix(ch_existing_videos)

    // --- Create atlas videos (carry plane) ---
    def ch_atlas_slices_with_plane = ch_atlas_slices.map { a, p -> tuple(a, params.axis_to_plane[a], p) }
    create_atlas_videos( ch_atlas_slices_with_plane )

    // Existing atlas videos discovered by expectation
    def ch_existing_atlas_videos = Channel.from(params.render_axes)
      .map { a ->
        def plane = params.axis_to_plane[a]
        def p = file("${params.video_out_dir}/${params.crop_region}_atlas_${plane}.mp4")
        tuple(plane, p)
      }
      .filter { plane, p -> p.exists() }

    // --- File-driven discovery (after renames/symlinks) ---
    // Comparison videos on disk: <Ds1>_<Ds2>_(sagittal|coronal|transverse)_<chslug>.mp4
    def compRegex = ~/^(.+?)_(.+?)_(sagittal|coronal|transverse)_([A-Za-z0-9._-]+)\.mp4$/
    def ch_existing_comp_videos_direct = Channel
      .fromPath("${params.comparison_out_dir}/*.mp4")
      .map { f ->
        def fname = f.getFileName().toString()
        def m = (fname =~ compRegex)
        m ? tuple(m[0][1], m[0][2], m[0][3], m[0][4], f) : null
      }
      .filter { it != null }

    // Atlas videos on disk: <REGION>_atlas_(sagittal|coronal|transverse).mp4
    def atlasRegex = ~('^' + params.crop_region + '_atlas_(sagittal|coronal|transverse)\\.mp4$')
    def ch_existing_atlas_videos_direct = Channel
      .fromPath("${params.video_out_dir}/${params.crop_region}_atlas_*.mp4")
      .map { f ->
        def fname = f.getFileName().toString()
        def m = (fname =~ atlasRegex)
        m ? tuple(m[0][1], f) : null    // (plane, file)
      }
      .filter { it != null }

    // Mix new + expected + file-driven atlas videos
    def ch_atlas_videos = create_atlas_videos.out
      .mix(ch_existing_atlas_videos)
      .mix(ch_existing_atlas_videos_direct)

    // --- Build comparison pairs (same plane & channel); A<B uniqueness ---
    def ch_video_pairs = ch_videos.combine(ch_videos)
      .filter { d1, a1, pl1, i1, n1, s1, f1,
                d2, a2, pl2, i2, n2, s2, f2 ->
        pl1 == pl2 && s1 == s2 && d1 < d2
      }
      .map { ds1_id, ax1, plane, ch_idx1, ch_name1, ch_slug, vid1,
             ds2_id, ax2, plane2, ch_idx2, ch_name2, ch_slug2, vid2 ->
        tuple(ds1_id, ds2_id, plane, ch_slug, vid1, vid2,
              params.dataset_map[ds1_id], params.dataset_map[ds2_id], ch_name1)
      }

    // Create missing comparison videos
    create_comparison_video( ch_video_pairs )

    def ch_overlay_targets = Channel
      .fromPath("${params.comparison_out_dir}/*.mp4")
      .map { f ->
        def m = (f.getFileName().toString() =~ compRegex)
        if (!m) return null
        def ds1   = m[0][1]
        def ds2   = m[0][2]
        def plane = m[0][3]
        def ch    = m[0][4]
        def atlas = file("${params.video_out_dir}/${params.crop_region}_atlas_${plane}.mp4")
        if (!atlas.exists()) return null
        tuple(ds1, ds2, plane, ch, f, atlas)
      }
      .filter { it != null }
      .distinct()

    overlay_atlas_on_comparison( ch_overlay_targets )

    
    def ch_atlas_by_plane = ch_atlas_videos.map { plane, file -> tuple(plane, file) }
    def ch_pairs_for_join = ch_video_pairs.map { ds1_id, ds2_id, plane, ch_slug, vid1, vid2, ds1_n, ds2_n, ch_n ->
        tuple(plane, ds1_id, ds2_id, ch_slug, vid1, vid2, ds1_n, ds2_n, ch_n)
    }
    def ch_sbs_inputs = ch_pairs_for_join.combine(ch_atlas_by_plane, by: 0)
    create_side_by_side_atlas_video( ch_sbs_inputs )

    // --- Generate BVV View States (runs before rendering) ---
    def ch_view_state_input = ch_warped_final
        .combine(ch_atlas)
        .map { dataset, zarr_path, atlas_path ->
            tuple(dataset, zarr_path, atlas_path)
        }
        .first()  // Only need to generate view states once (they're dataset-agnostic)

    generate_bvv_view_states( ch_view_state_input )

    // --- BVV Volume Rendering (runs after all other steps, single dataset) ---
    // Restrict to one dataset for now (configurable via params.bvv_dataset)
    def ch_bvv_dataset = ch_warped_final
        .filter { d, zarr_path -> d == params.bvv_dataset }

    def ch_bvv_rendering_in = ch_bvv_dataset
        .combine(ch_atlas)
        .combine(Channel.from(params.bvv_regions))
        .combine(Channel.from(params.bvv_channels))
        .combine(Channel.from(params.bvv_colors))
        .map { dataset, zarr_path, atlas_path, region, channel, color ->
            // For now, always use the global full-dataset view state
            def view_state_file = file("${params.bvv_view_states_dir}/full_dataset.view")
            tuple(dataset, zarr_path, atlas_path, region, channel, color, view_state_file)
        }

    bvv_volume_rendering( ch_bvv_rendering_in )
}

// ----------------------------------------------------
// -- Steps
// ----------------------------------------------------

process ome_zarr_conversion {
    label 'high_resources'
    tag "$dataset"
    conda "envs/ome-zarr-atlas.yaml"
    publishDir "${params.results_root}/01_OME-ZARR_Conversion", mode: 'copy'

    input:
    tuple val(dataset), path(channel_dirs)

    output:
    tuple val(dataset), path("${dataset}.ome.zarr")

    when:
    !file("${params.results_root}/01_OME-ZARR_Conversion/${dataset}.ome.zarr").exists()

    script:
    // Use .zip and .collect for a cleaner, more robust way to build args
    def channel_args_str = params.channels.zip(channel_dirs).collect { ch, dir ->
        "--channel \"${ch}\" \"${dir.name}\""
    }.join(' ')
    
    """
    python -u ${baseDir}/scripts/01_convert_tiff_to_zarr.py \\
        ${channel_args_str} \\
        "${dataset}.raw.zarr" \\
        "${dataset}.ome.zarr" \\
        --voxel-size ${params.voxel_size} \\
        --chunk-size ${params.chunk_size} \\
        --overwrite

    ls -alh "${dataset}.ome.zarr" || true
    """
}

process create_atlas_zarr {
    label 'medium_resources'
    tag "create_atlas_zarr"
    conda "envs/ome-zarr-atlas.yaml"
    publishDir file(params.atlas_zarr_path).getParent(), mode: 'copy'

    input:
    path(atlas_nrrd)

    output:
    path( file(params.atlas_zarr_path).getName() )

    when:
    !file("${params.atlas_zarr_path}").exists()

    script:
    def out_name = file(params.atlas_zarr_path).getName()
    """
    python -u ${baseDir}/scripts/02_atlas_to_zarr.py \\
        "${atlas_nrrd}" \\
        "${out_name}" \\
        --upsample ${params.atlas_upsample} \\
        --base-voxel-size ${params.atlas_base_voxel} \\
        --chunk-size ${params.atlas_chunk_size} \\
        --overwrite
    """
}

process atlas_neuroglancer {
    label 'high_resources'
    tag "atlas_neuroglancer"
    conda "envs/ome-zarr-atlas.yaml"
    publishDir params.neuroglancer_atlas_dir, mode: 'copy'

    input:
    path(atlas_zarr)
    path(csv_file)

    output:
    path("atlas_ccf_2p5um_gaps.zarr")
    path("atlas_ccf_segment_properties")

    when:
    !file("${params.neuroglancer_atlas_dir}/atlas_ccf_2p5um_gaps.zarr").exists()

    script:
    """
    export NT=${task.cpus}
    python -u ${baseDir}/scripts/06_atlas_pyramid.py "${atlas_zarr}" pyramid.zarr
    python -u ${baseDir}/scripts/06_atlas_borders.py "${atlas_zarr}/0" pyramid.zarr borders.zarr
    python -u ${baseDir}/scripts/06_atlas_gaps.py "${atlas_zarr}/0" pyramid.zarr borders.zarr atlas_ccf_2p5um_gaps.zarr
    python -u ${baseDir}/scripts/06_atlas_segment_properties.py "${csv_file}" atlas_ccf_segment_properties
    """
}

process warp_to_atlas {
    label 'high_resources'
    tag "$dataset"
    cpus 8
    memory '128.GB'
    time '24.h'
    queue 'gpu'
    conda "envs/ome-zarr-atlas.yaml"
    publishDir "${params.atlas_results_root}", mode: 'copy'

    input:
    tuple val(dataset), path(input_zarr), path(atlas_zarr)

    output:
    tuple val(dataset), path("${dataset}/${params.atlas_out_name}")

    when:
    !file("${params.atlas_results_root}/${dataset}/${params.atlas_out_name}").exists()

    script:
    def sample_us = dataset.replace('-', '_')
    def reg_json  = "${params.reg_base}/Treier_${sample_us}/atlas_registration.json"
    def out_dir   = "${dataset}/${params.atlas_out_name}"

    """
    export OMP_NUM_THREADS=${task.cpus}
    export OPENBLAS_NUM_THREADS=${task.cpus}
    export MKL_NUM_THREADS=${task.cpus}
    export NUMEXPR_NUM_THREADS=${task.cpus}

    echo "==> Dataset: ${dataset}"
    echo "    zarr_path: ${input_zarr}"
    echo "    registration_json: ${reg_json}"
    echo "    output_dir: ${out_dir}"
    echo "    atlas_zarr_path: ${atlas_zarr}"
    echo "    atlas_scale: ${params.atlas_scale}"
    echo "    chunks: ${params.atlas_chunks}"

    python -u ${baseDir}/scripts/03_warp_raw_to_atlas.py \\
        --zarr-path "${input_zarr}" \\
        --registration-json "${reg_json}" \\
        --output-dir "${out_dir}" \\
        --atlas-zarr-path "${atlas_zarr}" \\
        --registration-scale "${params.registration_scale}" \\
        --ref-order "yxz" \\
        --mov-order "zyx" \\
        --chunks "${params.atlas_chunks}" \\
        --factors "2,2,2" \\
        --num-levels 7 \\
        --voxel-size "${params.atlas_voxel_um}"

    echo "Contents after write:"
    ls -alh "${out_dir}" || true
    """
}

process render_atlas_borders {
    label 'high_resources'
    tag "render_atlas_${params.crop_region}_${axis}"
    conda "envs/ome-zarr-atlas.yaml"
    publishDir "${params.render_out_dir}", mode: 'copy'

    input:
    tuple val(axis), path(atlas_zarr), path(csv_file)

    output:
    tuple val(axis), path("${params.crop_region}_borders/${axis}")

    when:
    !file("${params.render_out_dir}/${params.crop_region}_borders/${axis}").exists()

    script:
    def out_dir = "${params.crop_region}_borders/${axis}"
    """
    python -u ${baseDir}/scripts/04_render_atlas_border_slices.py \\
        --labels-path "${atlas_zarr}" \\
        --csv-path "${csv_file}" \\
        --output-dir "${out_dir}" \\
        --crop-region "${params.crop_region}" \\
        --prefix "${params.crop_region}_atlas" \\
        --cache-dir "${params.render_out_dir}" \\
        --border-thickness ${params.border_thickness} \\
        --text-size ${params.text_size} \\
        --axis "${axis}"
    """
}

process render_data_slices {
    label 'high_resources'
    tag "render_data_${dataset}_${axis}"
    conda "envs/ome-zarr-atlas.yaml"
    publishDir "${params.render_out_dir}", mode: 'copy'

    input:
    tuple val(dataset), path(warped_zarr), val(axis), path(atlas_zarr), path(csv_file)

    output:
    tuple val(dataset), val(axis), path("${dataset}/${axis}")

    when:
    !file("${params.render_out_dir}/${dataset}/${axis}").exists()

    script:
    def out_dir = "${dataset}/${axis}"
    """
    python -u ${baseDir}/scripts/04_render_slices.py \\
        --raw-path "${warped_zarr}/warped_data.zarr" \\
        --csv-path "${csv_file}" \\
        --labels-path "${atlas_zarr}" \\
        --output-dir "${out_dir}" \\
        --crop-region "${params.crop_region}" \\
        --cache-dir "${params.render_out_dir}" \\
        --axis "${axis}"
    """
}

process generate_masked_projections {
    label 'high_resources'
    tag "projections_${dataset}"
    conda "envs/ome-zarr-atlas.yaml"
    publishDir "${params.projection_out_dir}", mode: 'copy'

    input:
    tuple val(dataset), path(warped_zarr), path(atlas_zarr), path(csv_file)

    output:
    tuple val(dataset), path(dataset) // Publish the dataset-specific dir

    when:
    !file("${params.projection_out_dir}/${dataset}").exists()

    script:
    """
    mkdir -p "${params.metrics_dir}"
    python -u ${baseDir}/scripts/08_analysis_and_projection_regions.py \
      --raw-path "${warped_zarr}/warped_data.zarr" \
      --labels-path "${atlas_zarr}" \
      --csv-path "${csv_file}" \
      --output-dir "${dataset}" \
      --regions "${params.projection_regions}" \
      --cache-dir "${params.render_out_dir}" \
      --metrics-csv "${params.metrics_dir}/${dataset}.csv" \
      --crop-region "${params.crop_region}"  \
      --channel-names "${params.channels.join(',')}" \
      --voxel-size-um "${params.atlas_voxel_um}" \
      --dataset "${dataset}"
    """
}

process plot_metrics {
  label 'medium_resources'
  tag "plot_metrics"
  conda "envs/ome-zarr-atlas.yaml"
  publishDir "${params.metrics_plot_dir}", mode: 'copy'

  input:
  val(dummy)

  output:
  path("*.png"), optional: true
  path("NO_PLOTS.txt"), optional: true

  when:
  file(params.metrics_dir).exists()

  script:
  def ds_ids   = params.datasets.join(',')
  def ds_names = params.dataset_names.join(',')
  def chans    = params.channels.join(',')

  // map of dataset display names to colors, e.g. "BsxKO:cyan,BsxQ159K:magenta,BsxWT:yellow"
  def ds_colors_str = params.dataset_names
      .collect { n -> "${n}:${params.dataset_colors[n]}" }
      .join(',')

  """
  set -e
  python -u ${baseDir}/scripts/09_plot_metrics.py \\
    --metrics-csv "${params.metrics_dir}/*.csv" \\
    --out-dir "." \\
    --datasets "${ds_ids}" \\
    --dataset-names "${ds_names}" \\
    --channels "${chans}" \\
    --dataset-colors "${ds_colors_str}"

  ls *.png >/dev/null 2>&1 || echo "No plots generated" > NO_PLOTS.txt
  """
}



process create_videos {
  label 'medium_resources'
  tag "create_video_data_${dataset}_${plane}_${params.crop_region}_${ch_slug}"
  conda "envs/ome-zarr-atlas.yaml"
  publishDir "${params.video_out_dir}", mode: 'copy'

  input:
  tuple val(dataset), val(axis), val(plane), path(slices_dir), val(ch_index), val(ch_name), val(ch_slug)

  output:
  tuple val(dataset), val(axis), val(plane), val(ch_index), val(ch_name), val(ch_slug),
        path("${dataset}_${plane}_${params.crop_region}_${ch_slug}.mp4")

  when:
  !file("${params.video_out_dir}/${dataset}_${plane}_${params.crop_region}_${ch_slug}.mp4").exists()

  script:
  def plane_uc   = (axis == 'X' ? 'ZY' : (axis == 'Y' ? 'XZ' : 'XY'))
  def plane_lc   = plane_uc.toLowerCase()
  def slice_pref = axis.toLowerCase()
  def out_video  = "${dataset}_${plane}_${params.crop_region}_${ch_slug}.mp4"
  def input_glob = "${slices_dir}/${params.crop_region}_raw_${plane_uc}_c${ch_index}/${params.crop_region}_raw_${plane_lc}_${slice_pref}*_c${ch_index}.png"

  """
  if ! compgen -G "${input_glob}" > /dev/null; then
    echo "No data slices found for ${dataset} ${axis} C${ch_index}" >&2
    echo "Looked for pattern: ${input_glob}" >&2
    exit 1
  fi

  ffmpeg -y -framerate ${params.video_framerate} -pattern_type glob -i "${input_glob}" \
    -c:v libx264 -pix_fmt yuv420p -crf ${params.video_crf} \
    "${out_video}"
  """
}

process create_atlas_videos {
  label 'medium_resources'
  tag "create_video_atlas_${plane}"
  conda "envs/ome-zarr-atlas.yaml"
  publishDir "${params.video_out_dir}", mode: 'copy'

  input:
  tuple val(axis), val(plane), path(slices_dir)

  output:
  tuple val(plane), path("${params.crop_region}_atlas_${plane}.mp4")

  when:
  !file("${params.video_out_dir}/${params.crop_region}_atlas_${plane}.mp4").exists()

  script:
  def plane_uc   = (axis == 'X' ? 'ZY' : (axis == 'Y' ? 'XZ' : 'XY'))
  def plane_lc   = plane_uc.toLowerCase()
  def slice_pref = axis.toLowerCase()
  def out_video  = "${params.crop_region}_atlas_${plane}.mp4"
  def input_glob = "${slices_dir}/${params.crop_region}_atlas_labels_${plane_uc}/${params.crop_region}_atlas_labels_${plane_lc}_${slice_pref}*.png"

  """
  if ! compgen -G "${input_glob}" > /dev/null; then
    echo "No atlas slices found for ${axis}" >&2
    echo "Looked for pattern: ${input_glob}" >&2
    exit 1
  fi

  ffmpeg -y -framerate ${params.video_framerate} -pattern_type glob -i "${input_glob}" \
    -c:v libx264 -pix_fmt yuv420p -crf ${params.video_crf} \
    "${out_video}"
  """
}

process create_comparison_video {
  label 'medium_resources'
  tag "compare_${ds1_name}_vs_${ds2_name}_${plane}_${ch_slug}"
  conda "envs/ome-zarr-atlas.yaml"
  publishDir "${params.comparison_out_dir}", mode: 'copy'

  input:
  tuple val(ds1_id), val(ds2_id), val(plane), val(ch_slug), path(video1), path(video2),
        val(ds1_name), val(ds2_name), val(ch_name)

  output:
  tuple val(ds1_name), val(ds2_name), val(plane), val(ch_slug),
        path("${ds1_name}_${ds2_name}_${plane}_${ch_slug}.mp4")

  when:
  !file("${params.comparison_out_dir}/${ds1_name}_${ds2_name}_${plane}_${ch_slug}.mp4").exists()

  script:
  def out_name = "${ds1_name}_${ds2_name}_${plane}_${ch_slug}.mp4"
  def crf      = params.video_crf
  def fontsize = params.video_comp_fontsize

  // Single source of truth for colors
  def c1 = params.dataset_colors[ds1_name] ?: 'green'
  def c2 = params.dataset_colors[ds2_name] ?: 'magenta'

  // Map color name → lutrgb expression (grayscale → pseudo-RGB)
  def lut = [
    'cyan':    'r=0:g=val:b=val',
    'magenta': 'r=val:g=0:b=val',
    'yellow':  'r=val:g=val:b=0',
    'green':   'r=0:g=val:b=0',
    'white':   'r=val:g=val:b=val'
  ]
  def ds1_color_txt  = c1
  def ds1_color_filt = lut[c1] ?: 'r=val:g=val:b=val'
  def ds2_color_txt  = c2
  def ds2_color_filt = lut[c2] ?: 'r=val:g=val:b=val'

  def ds1_name_esc = ds1_name.replaceAll("'", "\\\\'")
  def ds2_name_esc = ds2_name.replaceAll("'", "\\\\'")
  def filter =
      "[0:v]format=gray,lutrgb=${ds1_color_filt}[v1];" +
      "[1:v]format=gray,lutrgb=${ds2_color_filt}[v2];" +
      "[v1][v2]blend=all_mode=screen[blended];" +
      "[blended]drawtext=text='${ds1_name_esc}':x=10:y=10:fontcolor=${ds1_color_txt}:fontsize=${fontsize}[t1];" +
      "[t1]drawtext=text='${ds2_name_esc}':x=w-tw-10:y=10:fontcolor=${ds2_color_txt}:fontsize=${fontsize}[t2];" +
      "[t2]format=yuv420p"

  """
  set -e
  ffmpeg -y -loglevel error \
    -i "${video1}" -i "${video2}" \
    -filter_complex "${filter}" \
    -c:v libx264 -crf ${crf} -pix_fmt yuv420p \
    "${out_name}"
  """
}

process overlay_atlas_on_comparison {
    label 'medium_resources'
    tag "compare_atlas_${ds1_name}_vs_${ds2_name}_${plane}_${ch_slug}"
    conda "envs/ome-zarr-atlas.yaml"
    publishDir "${params.comparison_atlas_overlay_dir}", mode: 'copy'
    // Optional: avoid fragile symlinks on some FS
    // stageInMode 'copy'

    input:
    tuple val(ds1_name), val(ds2_name), val(plane), val(ch_slug), path(comparison_video), path(atlas_video)

    output:
    path("${ds1_name}_${ds2_name}_${plane}_${ch_slug}_atlas_overlay.mp4")

    when:
    !file("${params.comparison_atlas_overlay_dir}/${ds1_name}_${ds2_name}_${plane}_${ch_slug}_atlas_overlay.mp4").exists()

    script:
    def crf = params.video_crf ?: 18
    """
    set -euo pipefail

    echo "== Staged files =="
    ls -lah

    echo "== Inputs =="
    echo "comparison_video: ${comparison_video}"
    echo "atlas_video:      ${atlas_video}"

    # Sanity checks to fail fast with a clear message
    [[ -f "${comparison_video}" ]] || { echo "Missing comparison_video"; exit 1; }
    [[ -f "${atlas_video}" ]] || { echo "Missing atlas_video"; exit 1; }

    ffmpeg -y -loglevel error \
      -i "${comparison_video}" \
      -i "${atlas_video}" \
      -filter_complex "[1:v]split[ov][a];[a]format=gray[alpha];[ov][alpha]alphamerge[fg];[0:v][fg]overlay=shortest=1[outv]" \
      -map "[outv]" -c:v libx264 -crf ${crf} -pix_fmt yuv420p \
      "${ds1_name}_${ds2_name}_${plane}_${ch_slug}_atlas_overlay.mp4"
    """
}

process create_side_by_side_atlas_video {
    label 'medium_resources'
    tag "sbs_atlas_${ds1_name}_vs_${ds2_name}_${plane}_${ch_slug}"
    conda "envs/ome-zarr-atlas.yaml"
    publishDir "${params.comparison_sbs_dir}", mode: 'copy'

    input:
    tuple val(plane), val(ds1_id), val(ds2_id), val(ch_slug), path(video1), path(video2),
          val(ds1_name), val(ds2_name), val(ch_name), path(atlas_video)

    output:
    tuple val(ds1_name), val(ds2_name), val(plane), val(ch_slug),
          path("${ds1_name}_${ds2_name}_${plane}_${ch_slug}_side_by_side.mp4")

    when:
    !file("${params.comparison_sbs_dir}/${ds1_name}_${ds2_name}_${plane}_${ch_slug}_side_by_side.mp4").exists()

    script:
    def out_name = "${ds1_name}_${ds2_name}_${plane}_${ch_slug}_side_by_side.mp4"
    def crf      = params.video_crf ?: 18
    def fontsize = params.video_comp_fontsize

    // 1. Get Colors
    def c1 = params.dataset_colors[ds1_name] ?: 'white'
    def c2 = params.dataset_colors[ds2_name] ?: 'white'

    // 2. Define LUTs to tint the white atlas lines to the target color
    //    (Black background remains black because r=0, g=0, b=0 -> val=0)
    def color_lut = [
        'cyan':    'r=0:g=val:b=val',
        'magenta': 'r=val:g=0:b=val',
        'yellow':  'r=val:g=val:b=0',
        'green':   'r=0:g=val:b=0',
        'red':     'r=val:g=0:b=0',
        'blue':    'r=0:g=0:b=val',
        'white':   'r=val:g=val:b=val'
    ]
    
    // Fallback to white if color not found
    def lut1 = color_lut[c1] ?: 'r=val:g=val:b=val'
    def lut2 = color_lut[c2] ?: 'r=val:g=val:b=val'

    def ds1_name_esc = ds1_name.replaceAll("'", "\\\\'")
    def ds2_name_esc = ds2_name.replaceAll("'", "\\\\'")

    // FFmpeg Filter Logic:
    // 1. [2:v]split=4: Split atlas into 4 streams (Color1, Alpha1, Color2, Alpha2)
    // 2. Process LEFT: Tint Color1 -> Merge with Alpha1 -> Overlay on Video1
    // 3. Process RIGHT: Tint Color2 -> Merge with Alpha2 -> Overlay on Video2
    // 4. Add Text -> HStack
    def filter = 
        "[2:v]split=4[a1_base][a1_mask][a2_base][a2_mask];" +
        
        // --- Left Side Processing ---
        // Tint the atlas lines
        "[a1_base]lutrgb=${lut1}[a1_colored];" + 
        // Prepare alpha mask (grayscale)
        "[a1_mask]format=gray[a1_alpha];" +
        // Merge tinted lines + alpha -> Transparent Overlay
        "[a1_colored][a1_alpha]alphamerge[a1_final];" +
        // Overlay onto Video 1
        "[0:v][a1_final]overlay=shortest=1[v1_ov];" +

        // --- Right Side Processing ---
        "[a2_base]lutrgb=${lut2}[a2_colored];" +
        "[a2_mask]format=gray[a2_alpha];" +
        "[a2_colored][a2_alpha]alphamerge[a2_final];" +
        "[1:v][a2_final]overlay=shortest=1[v2_ov];" +

        // --- Text & Stack ---
        "[v1_ov]drawtext=text='${ds1_name_esc}':x=10:y=10:fontcolor=${c1}:fontsize=${fontsize}[left];" +
        "[v2_ov]drawtext=text='${ds2_name_esc}':x=10:y=10:fontcolor=${c2}:fontsize=${fontsize}[right];" +
        "[left][right]hstack[out]"

    """
    set -euo pipefail
    ffmpeg -y -loglevel error \
      -i "${video1}" \
      -i "${video2}" \
      -i "${atlas_video}" \
      -filter_complex "${filter}" \
      -map "[out]" -c:v libx264 -crf ${crf} -pix_fmt yuv420p \
      "${out_name}"
    """
}

process assemble_projection_panels {
    label 'high_resources'
    tag "assemble_projection_panels"
    conda "envs/ome-zarr-atlas.yaml"
    publishDir "${params.projection_out_dir}", mode: 'copy'

    input:
    val(dummy)

    output:
    path("panels")           // directory with panels and comparisons inside

    when:
    !file("${params.projection_out_dir}/panels").exists()

    script:
    def ds_ids   = params.datasets.join(',')
    def ds_names = params.dataset_names.join(',')
    def chans    = params.channels.join(',')

    // Map for PNG titles & overlays in Python
    def ds_colors_str = params.dataset_names
        .collect { n -> "${n}:${params.dataset_colors[n]}" }
        .join(',')

    // 2D slice keys → plane labels used by the Python script
    // xy corresponds to Z, yz→X, xz→Y
    def plane_labels = [
      'xy': params.axis_to_plane['Z'],
      'yz': params.axis_to_plane['X'],
      'xz': params.axis_to_plane['Y']
    ]
    def plane_labels_str = plane_labels.collect { k, v -> "${k}:${v}" }.join(',')

    """
    set -e

    # mirror inputs into the work dir so the python script can read them from "."
    ln -s "${params.projection_out_dir}"/* . || true

    python -u ${baseDir}/scripts/08_assemble_max_projections.py \\
    --projections-root "." \\
    --dataset-ids "${ds_ids}" \\
    --dataset-names "${ds_names}" \\
    --channels "${chans}" \\
    --out-dir "panels" \\
    --plane-labels "${plane_labels_str}" \\
    --dataset-colors "${ds_colors_str}" \\
    --title-rel-size 0.05 --label-rel-size 0.02

    echo "Produced:"
    find panels -maxdepth 2 -type f -print | sed 's/^/  /'
"""
}

process generate_bvv_view_states {
    label 'medium_resources'
    tag "generate_view_states"
    cpus 4
    memory '16.GB'
    time '1.h'
    publishDir "${params.bvv_view_states_dir}", mode: 'copy'

    input:
    tuple val(dataset), path(warped_zarr), path(atlas_zarr)

    output:
    path("*.view")

    when:
    !file("${params.bvv_view_states_dir}/full_dataset.view").exists()

    script:
    def zarr_path = "${warped_zarr}/warped_data.zarr"
    def regions_str = params.bvv_regions.join(",")
    
    """
    set -e
    
    # Activate micromamba ome-zarr environment
    eval "\$(micromamba shell hook --shell bash)"
    micromamba activate ome-zarr
    
    python -u ${baseDir}/scripts/10_generate_bvv_view_states.py \\
        --zarr-path "${zarr_path}" \\
        --atlas-zarr-path "${atlas_zarr}" \\
        --csv-path "${params.render_csv}" \\
        --output-dir "." \\
        --view-type both \\
        --regions "${regions_str}" \\
        --voxel-size "${params.atlas_voxel_um}"
    """
}

process bvv_volume_rendering {
    label 'high_resources'
    tag "bvv_${dataset}_${region}_${ch_name}"
    cpus 4
    memory '32.GB'
    time '4.h'
    publishDir "${params.bvv_rendering_out_dir}", mode: 'copy'
    clusterOptions = { "--partition=gpu" }

    input:
    tuple val(dataset), path(warped_zarr), path(atlas_zarr), val(region), val(ch_name), val(color), path(view_state)

    output:
    tuple val(dataset), val(region), val(ch_name), path("${dataset}_${region}_${ch_name}/masked_rendering_maxproj_C2")

    when:
    !file("${params.bvv_rendering_out_dir}/${dataset}_${region}_${channel}").exists()

    script:
    // warped_zarr is the directory containing warped_data.zarr
    // It is staged in the process workDir, while Gradle runs from the bvv_project subdir,
    // so reference it one level up.
    def zarr_path = "../${warped_zarr}/warped_data.zarr"
    // view_state is also staged in the Nextflow workDir
    def view_state_rel = "../${view_state}"
    def output_base = "${dataset}_${region}_${ch_name}"
    def bvv_project = params.bvv_project_path
    
    """
    set -e
    
    # Activate micromamba n5blosc environment
    eval "\$(micromamba shell hook --shell bash)"
    micromamba activate n5blosc
    # Use parameter expansion to avoid 'unbound variable' errors when these vars are unset
    export LD_LIBRARY_PATH="\$CONDA_PREFIX/lib:\${LD_LIBRARY_PATH:-}"
    export JNA_LIBRARY_PATH="\$CONDA_PREFIX/lib:\${JNA_LIBRARY_PATH:-}"
    export PATH="\$CONDA_PREFIX/bin:\${PATH:-}"
    export XDG_RUNTIME_DIR="/tmp/runtime-\$(id -u)"
    mkdir -p "\$XDG_RUNTIME_DIR"

    # Use a per-task Gradle cache to avoid contention with IDE or other jobs
    export GRADLE_USER_HOME="\$PWD/.gradle"
    
    # Copy essential BVV project files to work directory
    mkdir -p bvv_project
    cp -r ${bvv_project}/* bvv_project/
    chmod +x bvv_project/gradlew
    
    cd bvv_project
    
    # Run BVV rendering with xvfb
    # Output will be created in: masked_rendering_maxproj_C2/warped_data.zarr_frames
    # We'll move it to the expected location after rendering
        xvfb-run -a --server-args="-screen 0 1920x1200x24" bash -lc "
        ./gradlew clean run --no-daemon --args=\\"${region} ${zarr_path} ${ch_name} ${color} ${view_state_rel} ../${output_base}\\"
    " || true
    
    cd ..
    
    # Main.java creates: {outputBaseDir}/masked_rendering_maxproj_C2/{zarr_name}_frames
    # We pass outputBaseDir as ${output_base}, so output is in:
    # ${output_base}/masked_rendering_maxproj_C2/warped_data.zarr_frames
    # Ensure the directory structure exists for Nextflow
    mkdir -p "${output_base}/masked_rendering_maxproj_C2"
    """
}

