use std::{
    env, fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn git_output(workspace: &PathBuf, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(workspace)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn write_build_stamp(workspace: &PathBuf, out_dir: &PathBuf) -> String {
    let short = git_output(workspace, &["rev-parse", "--short=10", "HEAD"])
        .unwrap_or_else(|| "unknown".to_string());
    let branch = git_output(workspace, &["rev-parse", "--abbrev-ref", "HEAD"])
        .unwrap_or_else(|| "unknown".to_string());
    let dirty = git_output(
        workspace,
        &["status", "--porcelain", "--untracked-files=no"],
    )
    .map(|s| !s.is_empty())
    .unwrap_or(false);
    let commit_date = git_output(
        workspace,
        &[
            "log",
            "-1",
            "--format=%cd",
            "--date=format-local:%Y-%m-%dT%H:%M:%S",
        ],
    )
    .unwrap_or_default();
    let build_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let tag = env::var("ALVR_BUILD_TAG").unwrap_or_else(|_| "default".to_string());

    let dirty_suffix = if dirty { "-dirty" } else { "" };
    let stamp = format!(
        "v{} commit={}{}{} branch={} tag={} built_unix={} commit_date={}",
        env::var("CARGO_PKG_VERSION").unwrap_or_default(),
        short,
        dirty_suffix,
        "",
        branch,
        tag,
        build_unix,
        commit_date
    );

    // C++ macro literal: strip quotes, backslashes and newlines.
    let c_literal: String = stamp
        .chars()
        .map(|c| match c {
            '"' | '\\' | '\n' | '\r' => '_',
            c => c,
        })
        .collect();

    let header = format!("#pragma once\n#define ALVR_SERVER_BUILD_STAMP \"{c_literal}\"\n");
    fs::write(out_dir.join("build_stamp.hpp"), header).unwrap();

    // Re-run when HEAD or its branch ref moves (works in worktrees via --git-path).
    if let Some(head_path) = git_output(workspace, &["rev-parse", "--git-path", "HEAD"]) {
        let p = PathBuf::from(&head_path);
        let p = if p.is_absolute() {
            p
        } else {
            workspace.join(p)
        };
        if p.exists() {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }
    if let Some(ref_name) = git_output(workspace, &["symbolic-ref", "-q", "HEAD"]) {
        if let Some(ref_path) = git_output(workspace, &["rev-parse", "--git-path", &ref_name]) {
            let p = PathBuf::from(&ref_path);
            let p = if p.is_absolute() {
                p
            } else {
                workspace.join(p)
            };
            if p.exists() {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
        if let Some(packed) = git_output(workspace, &["rev-parse", "--git-path", "packed-refs"]) {
            let p = PathBuf::from(&packed);
            let p = if p.is_absolute() {
                p
            } else {
                workspace.join(p)
            };
            if p.exists() {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
    }

    println!("cargo:rerun-if-env-changed=ALVR_BUILD_TAG");
    println!("cargo:rustc-env=ALVR_SERVER_BUILD_STAMP={stamp}");
    stamp
}

fn get_vulkan_headers_path(platform_name: &str) -> PathBuf {
    alvr_filesystem::deps_dir()
        .join(if platform_name == "linux" {
            "linux"
        } else {
            "windows"
        })
        .join("vulkan-headers/include")
}

fn get_ffmpeg_path(platform_name: &str) -> PathBuf {
    let ffmpeg_path = alvr_filesystem::deps_dir()
        .join(if platform_name == "linux" {
            "linux"
        } else {
            "windows"
        })
        .join("ffmpeg");

    if platform_name == "linux" {
        ffmpeg_path.join("alvr_build")
    } else {
        ffmpeg_path
    }
}

#[cfg(all(target_os = "linux", feature = "gpl"))]
fn get_linux_x264_path() -> PathBuf {
    alvr_filesystem::deps_dir().join("linux/x264/alvr_build")
}

fn main() {
    let platform_name = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let workspace_dir = alvr_filesystem::workspace_dir();
    write_build_stamp(&workspace_dir, &out_dir);

    let platform_subpath = match platform_name.as_str() {
        "windows" => "cpp/platform/win32",
        "linux" => "cpp/platform/linux",
        "macos" => "cpp/platform/macos",
        _ => panic!(),
    };

    let common_iter = walkdir::WalkDir::new("cpp")
        .into_iter()
        .filter_entry(|entry| {
            entry.file_name() != "tools"
                && entry.file_name() != "platform"
                && (platform_name != "macos" || entry.file_name() != "amf")
                && (platform_name != "linux" || entry.file_name() != "amf")
        });

    let platform_iter = walkdir::WalkDir::new(platform_subpath).into_iter();

    let cpp_paths = common_iter
        .chain(platform_iter)
        .filter_map(|maybe_entry| maybe_entry.ok())
        .map(|entry| entry.into_path())
        .collect::<Vec<_>>();

    let source_files_paths = cpp_paths.iter().filter(|path| {
        path.extension()
            .filter(|ext| {
                let ext_str = ext.to_string_lossy();
                ext_str == "c" || ext_str == "cpp"
            })
            .is_some()
    });

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .files(source_files_paths)
        .flag_if_supported("-std=c++20")
        .flag_if_supported("-fdiagnostics-color=always")
        .include(workspace_dir.join("openvr/headers"))
        .include(&out_dir)
        .include("cpp");

    if platform_name == "windows" {
        build
            .debug(false) // This is because we cannot link to msvcrtd (see below)
            .flag("/permissive-")
            .define("NOMINMAX", None)
            .define("_WINSOCKAPI_", None)
            .define("_MBCS", None)
            .define("_MT", None);
    } else if platform_name == "macos" {
        build.define("__APPLE__", None);
    }

    #[cfg(debug_assertions)]
    build.define("ALVR_DEBUG_LOG", None);

    let gpl_or_linux = cfg!(feature = "gpl") || platform_name == "linux";

    if gpl_or_linux {
        let ffmpeg_path = get_ffmpeg_path(&platform_name);

        assert!(ffmpeg_path.join("include").exists());

        let vulkan_headers = get_vulkan_headers_path(&platform_name);
        assert!(vulkan_headers.exists());
        build.include(vulkan_headers);

        build.include(ffmpeg_path.join("include"));

        // Installed by prepare-deps unless --no-nvidia was passed. The NvEnc
        // pipeline uses it to import frames into CUDA itself.
        let nv_codec_headers =
            alvr_filesystem::deps_dir().join("linux/nv-codec-headers/build/include");
        if platform_name == "linux" && nv_codec_headers.exists() {
            build.include(nv_codec_headers);
        }
    }

    if platform_name == "linux" {
        #[cfg(all(target_os = "linux", feature = "gpl"))]
        {
            let x264_path = get_linux_x264_path();

            assert!(x264_path.join("include").exists());
            build.include(x264_path.join("include"));
        }
    }

    #[cfg(feature = "gpl")]
    build.define("ALVR_GPL", None);

    if platform_name == "windows" {
        let vpl_path = alvr_filesystem::deps_dir().join("windows/libvpl/alvr_build");
        let vpl_include_path = vpl_path.join("include");
        let vpl_lib_path = vpl_path.join("lib");

        println!(
            "cargo:rustc-link-search=native={}",
            vpl_lib_path.to_string_lossy()
        );

        build.define("ONEVPL_EXPERIMENTAL", None);
        build.include(vpl_include_path);
        println!("cargo:rustc-link-lib=vpl");
    }

    build.compile("bindings");

    if platform_name == "linux" {
        #[cfg(all(target_os = "linux", feature = "gpl"))]
        {
            let x264_path = get_linux_x264_path();
            let x264_lib_path = x264_path.join("lib");

            println!(
                "cargo:rustc-link-search=native={}",
                x264_lib_path.to_string_lossy()
            );

            let x264_pkg_path = x264_lib_path.join("pkgconfig");
            assert!(x264_pkg_path.exists());

            let x264_pkg_path = x264_pkg_path.to_string_lossy().to_string();
            unsafe {
                env::set_var(
                    "PKG_CONFIG_PATH",
                    env::var("PKG_CONFIG_PATH").map_or(x264_pkg_path.clone(), |old| {
                        format!("{x264_pkg_path}:{old}")
                    }),
                )
            };
            println!("cargo:rustc-link-lib=static=x264");

            #[cfg(target_os = "linux")]
            pkg_config::Config::new()
                .statik(true)
                .probe("x264")
                .unwrap();
        }
    }

    // ffmpeg
    if gpl_or_linux {
        let ffmpeg_path = get_ffmpeg_path(&platform_name);
        let ffmpeg_lib_path = ffmpeg_path.join("lib");

        assert!(ffmpeg_lib_path.exists());

        println!(
            "cargo:rustc-link-search=native={}",
            ffmpeg_lib_path.to_string_lossy()
        );

        if platform_name == "linux" {
            let ffmpeg_pkg_path = ffmpeg_lib_path.join("pkgconfig");
            assert!(ffmpeg_pkg_path.exists());

            let ffmpeg_pkg_path = ffmpeg_pkg_path.to_string_lossy().to_string();
            unsafe {
                env::set_var(
                    "PKG_CONFIG_PATH",
                    env::var("PKG_CONFIG_PATH").map_or(ffmpeg_pkg_path.clone(), |old| {
                        format!("{ffmpeg_pkg_path}:{old}")
                    }),
                )
            };

            #[cfg(target_os = "linux")]
            {
                let pkg = pkg_config::Config::new().statik(true).to_owned();

                for lib in ["libavutil", "libavfilter", "libavcodec"] {
                    pkg.probe(lib).unwrap();
                }
            }
        } else if platform_name == "windows" {
            for lib in ["avutil", "avfilter", "avcodec", "swscale"] {
                println!("cargo:rustc-link-lib={lib}");
            }
        }
    }

    bindgen::builder()
        .clang_arg("-xc++")
        .header("cpp/alvr_server/bindings.h")
        .derive_default(true)
        .generate()
        .unwrap()
        .write_to_file(out_dir.join("bindings.rs"))
        .unwrap();

    if platform_name == "linux" {
        // A build script's cfg! describes the host, so read the target from cargo.
        let openvr_lib_dir = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
            Ok("aarch64") => "linuxarm64",
            _ => "linux64",
        };
        println!(
            "cargo:rustc-link-search=native={}",
            alvr_filesystem::workspace_dir()
                .join("openvr/lib")
                .join(openvr_lib_dir)
                .to_string_lossy()
        );
        println!("cargo:rustc-link-lib=openvr_api");
        // dladdr() for reporting the loaded driver .so path.
        println!("cargo:rustc-link-lib=dl");
    } else if platform_name == "windows" {
        println!(
            "cargo:rustc-link-search=native={}",
            alvr_filesystem::workspace_dir()
                .join("openvr/lib/win64")
                .to_string_lossy()
        );
        println!("cargo:rustc-link-lib=openvr_api");
    }

    if platform_name == "linux" {
        #[cfg(target_os = "linux")]
        {
            pkg_config::Config::new().probe("vulkan").unwrap();

            #[cfg(not(feature = "gpl"))]
            pkg_config::Config::new().probe("x264").unwrap();
        }

        // fail build if there are undefined symbols in final library
        println!("cargo:rustc-cdylib-link-arg=-Wl,--no-undefined");
    }

    for path in cpp_paths {
        println!("cargo:rerun-if-changed={}", path.to_string_lossy());
    }

    for path in walkdir::WalkDir::new(alvr_filesystem::workspace_dir().join("openvr/headers"))
        .into_iter()
        .filter_map(|e| e.ok())
        .map(|e| e.into_path())
    {
        println!("cargo:rerun-if-changed={}", path.to_string_lossy());
    }
}
