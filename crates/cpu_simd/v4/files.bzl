"""Takes sources from another crate's NAME_files, which has all of its package's own files."""

def _path(file):
    return file.short_path.removeprefix(file.owner.package + "/")

def _files_of_impl(ctx):
    under = ctx.attr.under
    files = [it for it in ctx.files.crate if _path(it) == under or _path(it).startswith(under + "/")]
    if not files:
        fail("%s has no %s" % (ctx.attr.crate.label, under))
    return DefaultInfo(files = depset(files))

files_of = rule(
    doc = "The file `under`, or those in that folder.",
    implementation = _files_of_impl,
    attrs = {
        "crate": attr.label(mandatory = True),
        "under": attr.string(mandatory = True),
    },
)

def _with_module_impl(ctx):
    links = {}
    for file in ctx.files.crate:
        if not _path(file).startswith("src/"):
            continue
        name = _path(file).removeprefix("src/")
        link = ctx.actions.declare_file("%s/%s" % (ctx.label.name, name))
        links[name] = link
        ctx.actions.symlink(output = link, target_file = ctx.file.module if name == ctx.file.module.basename else file)
    for name in ["lib.rt", ctx.file.module.basename]:
        if name not in links:
            fail("%s has no src/%s" % (ctx.attr.crate.label, name))
    return [
        DefaultInfo(files = depset(links.values())),
        OutputGroupInfo(root = depset([links["lib.rt"]])),
    ]

with_module = rule(
    doc = "A crate's src/, with `module` for the file there of the same name. Its output group `root` is lib.rt.",
    implementation = _with_module_impl,
    attrs = {
        "crate": attr.label(mandatory = True),
        "module": attr.label(allow_single_file = [".rt"], mandatory = True),
    },
)
