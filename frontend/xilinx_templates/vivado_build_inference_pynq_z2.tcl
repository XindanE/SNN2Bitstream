# This file is part of SNN2Bitstream.
# Copyright (C) 2026 Xindan Zhang, Sorbonne Université, CNRS, LIP6

# SNN2Bitstream is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# SNN2Bitstream is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

# Vivado block design for PYNQ-Z2 with the HLS "inference" IP.

set root_dir   [file normalize [pwd]]
set script_dir [file normalize [file dirname [info script]]]

if {$argc > 0} {
    set user_proj_name [lindex $argv 0]
} elseif {[info exists ::env(PROJECT_NAME)]} {
    set user_proj_name $::env(PROJECT_NAME)
} else {
    set user_proj_name "inference"
}

set board_tag  [expr {[info exists ::env(BOARD_TAG)] && $::env(BOARD_TAG) ne "" ? $::env(BOARD_TAG) : "pynqz2"}]
set proj_name  "${user_proj_name}_${board_tag}"
set proj_dir   [file normalize "$root_dir/vivado_${proj_name}"]

set ip_zip     [file normalize "$root_dir/hls_ip/export.zip"]
set ip_repo    [file normalize "$root_dir/hls_ip/inference_ip"]

set bd_name    design_1
set ps_name    ps7_0
set hls_ip_vlnv "xilinx.com:hls:inference:1.0"
set hls_ip_name inference_0
set gpio_name  axi_gpio_0
set part_name  "xc7z020clg400-1"
set clk_mhz    100

set ps7_config_file [file normalize "$script_dir/boards/pynq_z2_ps7.tcl"]
set leds_xdc        [file normalize "$script_dir/boards/pynq_z2_leds.xdc"]

puts "===> user_proj_name = $user_proj_name"
puts "===> proj_dir       = $proj_dir"
puts "===> part_name      = $part_name"

if {![file exists $ip_repo]} {
    file mkdir $ip_repo
    if {[file exists $ip_zip]} {
        puts "===> Unzipping HLS IP export.zip ..."
        exec unzip -o $ip_zip -d $ip_repo
    } else {
        puts "ERROR: HLS IP archive not found: $ip_zip"
        exit 1
    }
} else {
    puts "===> IP repository directory already exists, skipping unzip."
}

create_project -force $proj_name $proj_dir -part $part_name
set_property ip_repo_paths $ip_repo [current_project]
update_ip_catalog

create_bd_design $bd_name

source $ps7_config_file
set ps_vlnv [lindex [lsort -dictionary [get_ipdefs -all -filter {NAME == processing_system7}]] end]
create_bd_cell -type ip -vlnv $ps_vlnv $ps_name
set_property -dict $ps7_pynq_z2_config [get_bd_cells $ps_name]
set_property -dict [list \
    CONFIG.PCW_USE_M_AXI_GP0 {1} CONFIG.PCW_USE_M_AXI_GP1 {0} CONFIG.PCW_USE_S_AXI_GP0 {0} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} CONFIG.PCW_USE_S_AXI_HP1 {0} CONFIG.PCW_USE_S_AXI_HP2 {0} CONFIG.PCW_USE_S_AXI_HP3 {0} \
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
    CONFIG.PCW_EN_CLK0_PORT {1} CONFIG.PCW_EN_CLK1_PORT {0} CONFIG.PCW_EN_CLK2_PORT {0} CONFIG.PCW_EN_CLK3_PORT {0} \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $clk_mhz \
    CONFIG.PCW_USE_FABRIC_INTERRUPT {0} CONFIG.PCW_IRQ_F2P_INTR {0} \
    CONFIG.PCW_GPIO_EMIO_GPIO_ENABLE {0} CONFIG.PCW_I2C1_PERIPHERAL_ENABLE {0} \
] [get_bd_cells $ps_name]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" apply_board_preset "0" Master "Disable" Slave "Disable"} \
    [get_bd_cells $ps_name]

create_bd_cell -type ip -vlnv $hls_ip_vlnv $hls_ip_name

set gpio_vlnv [lindex [lsort -dictionary [get_ipdefs -all -filter {NAME == axi_gpio}]] end]
create_bd_cell -type ip -vlnv $gpio_vlnv $gpio_name
set_property -dict [list CONFIG.C_GPIO_WIDTH {4} CONFIG.C_ALL_OUTPUTS {1}] [get_bd_cells $gpio_name]
make_bd_intf_pins_external [get_bd_intf_pins $gpio_name/GPIO]
set_property name leds_4bits [get_bd_intf_ports -of_objects [get_bd_intf_nets -of_objects [get_bd_intf_pins $gpio_name/GPIO]]]

set clk "/$ps_name/FCLK_CLK0 ($clk_mhz MHz)"

apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
    Clk_master $clk Clk_slave $clk Clk_xbar $clk \
    Master /$ps_name/M_AXI_GP0 Slave /$gpio_name/S_AXI \
    ddr_seg Auto intc_ip {New AXI Interconnect} master_apm 0 \
] [get_bd_intf_pins $gpio_name/S_AXI]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
    Clk_master $clk Clk_slave $clk Clk_xbar $clk \
    Master /$ps_name/M_AXI_GP0 Slave /$hls_ip_name/s_axi_control \
    ddr_seg Auto intc_ip /ps7_0_axi_periph master_apm 0 \
] [get_bd_intf_pins $hls_ip_name/s_axi_control]

set n_port 0
foreach mp [get_bd_intf_pins -of_objects [get_bd_cells $hls_ip_name] -filter {MODE == Master}] {
    set intc [expr {$n_port == 0 ? "New AXI SmartConnect" : "/axi_smc"}]
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
        Clk_master $clk Clk_slave $clk Clk_xbar $clk \
        Master $mp Slave /$ps_name/S_AXI_HP0 \
        ddr_seg Auto intc_ip $intc master_apm 0 \
    ] [get_bd_intf_pins $ps_name/S_AXI_HP0]
    incr n_port
}

if {[llength [get_bd_nets -quiet -of_objects [get_bd_pins $hls_ip_name/ap_clk]]] == 0} {
    connect_bd_net [get_bd_pins $ps_name/FCLK_CLK0] [get_bd_pins $hls_ip_name/ap_clk]
}
if {[llength [get_bd_nets -quiet -of_objects [get_bd_pins $hls_ip_name/ap_rst_n]]] == 0} {
    connect_bd_net [get_bd_pins rst_ps7_0_${clk_mhz}M/peripheral_aresetn] [get_bd_pins $hls_ip_name/ap_rst_n]
}

assign_bd_address
regenerate_bd_layout

validate_bd_design
save_bd_design

set bd_file [get_files "$proj_dir/$proj_name.srcs/sources_1/bd/$bd_name/$bd_name.bd"]
make_wrapper -files $bd_file -top
add_files -norecurse "$proj_dir/$proj_name.srcs/sources_1/bd/$bd_name/hdl/${bd_name}_wrapper.v"
set_property top ${bd_name}_wrapper [current_fileset]
add_files -fileset constrs_1 -norecurse $leds_xdc
update_compile_order -fileset sources_1

if {[catch {exec nproc} n_cpu] || ![string is integer -strict $n_cpu]} {
    set n_cpu 8
}
set n_jobs [expr {$n_cpu < 16 ? $n_cpu : 16}]
set_param general.maxThreads 16

launch_runs synth_1 -jobs $n_jobs
wait_on_run synth_1

launch_runs impl_1 -to_step write_bitstream -jobs $n_jobs
wait_on_run impl_1

set xsa_file "$proj_dir/${user_proj_name}_${board_tag}.xsa"
write_hw_platform -fixed -force -include_bit -file $xsa_file

puts "===> Vivado build completed."
puts "     Project directory: $proj_dir"
puts "     Bitstream:         $proj_dir/$proj_name.runs/impl_1/${bd_name}_wrapper.bit"
puts "     XSA:               $xsa_file"

exit
