//! Links with the names of the vendor libraries.

use std::path::{Path, PathBuf};

const NAMES: [&str; 3] = ["libax_sys.so", "libax_engine.so", "libax_interpreter.so"];

/// Make the links in a directory. The shared library is in the directory of this program.
/// Gives the links.
#[cfg(unix)]
pub fn install(directory: &Path) -> Result<Vec<PathBuf>, String> {
    let describe = |path: &Path, error: std::io::Error| format!("{}: {error}", path.display());
    let program = std::env::current_exe().and_then(|p| p.canonicalize());
    let program = program.map_err(|e| e.to_string())?;
    let library = format!(
        "{}ax_sim{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let library = program.with_file_name(library);
    library.metadata().map_err(|e| describe(&library, e))?;
    std::fs::create_dir_all(directory).map_err(|e| describe(directory, e))?;
    let directory = directory
        .canonicalize()
        .map_err(|e| describe(directory, e))?;
    let mut links = Vec::new();
    for name in NAMES {
        let link = directory.join(name);
        // A file that is not a link can be the vendor library.
        match link.symlink_metadata() {
            Ok(file)
                if file.is_symlink() && link.canonicalize().ok().as_ref() == Some(&library) => {}
            Ok(_) => return Err(format!("{} exists", link.display())),
            Err(_) => {
                std::os::unix::fs::symlink(&library, &link).map_err(|e| describe(&link, e))?
            }
        }
        links.push(link);
    }
    Ok(links)
}

#[cfg(not(unix))]
pub fn install(_directory: &Path) -> Result<Vec<PathBuf>, String> {
    Err(format!("this system cannot use {}", NAMES.join(", ")))
}
