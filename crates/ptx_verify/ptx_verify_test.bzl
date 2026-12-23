"""Native Bazel test rule that executes the proved Rattle `ptx_verify_cli` binary
against raw production `.ptx` modules with zero external Bazel dependencies."""

def _ptx_verify_prod_test_impl(ctx):
    cli = ctx.executable.cli
    ptx_files = [f for f in ctx.files.ptx_groups if f.extension == "ptx"]
    args = " ".join(["'%s'" % f.short_path for f in ptx_files])
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(
        output = script,
        content = "#!/usr/bin/env bash\nset -euo pipefail\nexec '%s' %s\n" % (cli.short_path, args),
        is_executable = True,
    )
    runfiles = ctx.runfiles(files = [cli] + ptx_files).merge(
        ctx.attr.cli[DefaultInfo].default_runfiles,
    )
    return [DefaultInfo(executable = script, runfiles = runfiles)]

ptx_verify_prod_test = rule(
    implementation = _ptx_verify_prod_test_impl,
    attrs = {
        "cli": attr.label(executable = True, cfg = "target", mandatory = True),
        "ptx_groups": attr.label_list(allow_files = True, mandatory = True),
    },
    test = True,
)
